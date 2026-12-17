"""Anti-spam deliverability guard, rate-limited send ledger, and Gmail SMTP sender."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import re
import smtplib
import socket
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field

from core.config import AppConfig, load_app_config, resolve_path
from core.credentials_vault import CredentialsVault, is_valid_gmail_app_password
from core.outreach_generator import AI_SLOP_PHRASES

logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
URL_RE = re.compile(r"https?://[^\s<>()]+", re.I)

BLOCKED_ROLE_PREFIXES: tuple[str, ...] = (
    "noreply@",
    "no-reply@",
    "donotreply@",
    "do-not-reply@",
    "mailer-daemon@",
    "postmaster@",
    "bounce@",
)

SHORTENER_DOMAINS: tuple[str, ...] = (
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "rb.gy",
    "ow.ly",
    "is.gd",
    "cutt.ly",
)

SPAM_TRIGGER_PHRASES: tuple[str, ...] = (
    "100% free",
    "act now",
    "click here",
    "urgent response",
    "guaranteed interview",
    "limited time offer",
    "winner",
    "unsubscribe",
    "risk-free",
    "make money fast",
)

DANGEROUS_ATTACHMENT_EXTS: tuple[str, ...] = (".zip", ".rar", ".7z", ".exe", ".bat", ".cmd", ".js", ".scr")


class RateLimitExceededError(RuntimeError):
    """Raised when daily, hourly, or cooldown email limits would be violated."""


class SpamGuardBlockedError(ValueError):
    """Raised when DeliverabilityGuard detects high-risk spam or bounce triggers."""


class DeliverabilityReport(BaseModel):
    safe: bool
    risk_score: int = 0
    risk_level: str = "low"  # low | medium | high
    warnings: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    quota: dict[str, Any] = Field(default_factory=dict)


class EmailSendLedger:
    """SQLite telemetry ledger enforcing daily/hourly caps, cooldowns, and dedup."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_app_config()
        self.db_path = resolve_path(self.config.paths.database)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_table()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS email_send_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recipient_email TEXT NOT NULL,
                    recipient_domain TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body_hash TEXT NOT NULL,
                    sent_at_ts REAL NOT NULL,
                    sent_date TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_email_log_recipient ON email_send_log (recipient_email)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_email_log_ts ON email_send_log (sent_at_ts)"
            )
            conn.commit()

    @staticmethod
    def hash_body(subject: str, body: str) -> str:
        norm = re.sub(r"\s+", " ", f"{subject}\n{body}".strip().lower())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]

    def quota_status(self, now_ts: float | None = None) -> dict[str, Any]:
        now = now_ts if now_ts is not None else time.time()
        today_utc = datetime.fromtimestamp(now, tz=timezone.utc).date().isoformat()
        one_hour_ago = now - 3600.0
        cfg = self.config.outreach_email

        with self._connect() as conn:
            sent_today = int(
                conn.execute(
                    "SELECT COUNT(*) FROM email_send_log WHERE sent_date = ?", (today_utc,)
                ).fetchone()[0]
            )
            sent_hour = int(
                conn.execute(
                    "SELECT COUNT(*) FROM email_send_log WHERE sent_at_ts >= ?", (one_hour_ago,)
                ).fetchone()[0]
            )
            last_row = conn.execute(
                "SELECT MAX(sent_at_ts) FROM email_send_log"
            ).fetchone()
            last_ts = float(last_row[0]) if last_row and last_row[0] is not None else 0.0

        cooldown_remaining = (
            max(0, int(round(cfg.min_cooldown_seconds - (now - last_ts))))
            if last_ts > 0
            else 0
        )
        can_send = (
            sent_today < cfg.max_daily_emails
            and sent_hour < cfg.max_hourly_emails
            and cooldown_remaining == 0
        )
        return {
            "sent_today": sent_today,
            "max_daily": cfg.max_daily_emails,
            "sent_last_hour": sent_hour,
            "max_hourly": cfg.max_hourly_emails,
            "cooldown_remaining_sec": cooldown_remaining,
            "min_cooldown_seconds": cfg.min_cooldown_seconds,
            "can_send_now": can_send,
        }

    def was_recently_emailed(
        self, recipient_email: str, *, cooldown_days: int, now_ts: float | None = None
    ) -> bool:
        now = now_ts if now_ts is not None else time.time()
        cutoff = now - (cooldown_days * 86400.0)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM email_send_log
                WHERE recipient_email = ? AND sent_at_ts >= ?
                LIMIT 1
                """,
                (recipient_email.strip().lower(), cutoff),
            ).fetchone()
            return row is not None

    def is_duplicate_body_across_recipients(
        self, *, body_hash: str, recipient_email: str
    ) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM email_send_log
                WHERE body_hash = ? AND recipient_email != ?
                LIMIT 1
                """,
                (body_hash, recipient_email.strip().lower()),
            ).fetchone()
            return row is not None

    def record_send(
        self,
        *,
        recipient_email: str,
        subject: str,
        body: str,
        now_ts: float | None = None,
    ) -> None:
        now = now_ts if now_ts is not None else time.time()
        today_utc = datetime.fromtimestamp(now, tz=timezone.utc).date().isoformat()
        rec_low = recipient_email.strip().lower()
        domain = rec_low.split("@", 1)[1] if "@" in rec_low else ""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO email_send_log (
                    recipient_email, recipient_domain, subject, body_hash, sent_at_ts, sent_date
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (rec_low, domain, subject.strip(), self.hash_body(subject, body), now, today_utc),
            )
            conn.commit()


def verify_domain_accepts_mail(domain: str) -> tuple[bool, str]:
    """Check MX records (if dnspython installed) or DNS A/AAAA resolution to prevent bounces."""
    clean_domain = domain.strip().lower()
    if not clean_domain or "." not in clean_domain:
        return False, f"Invalid recipient domain '{domain}'"

    try:
        import dns.resolver  # type: ignore[import-not-found]

        try:
            answers = dns.resolver.resolve(clean_domain, "MX", lifetime=3.0)
            if len(answers) > 0:
                return True, "MX verified"
        except dns.resolver.NoAnswer:
            pass
        except dns.resolver.NXDOMAIN:
            return False, f"Recipient domain '{clean_domain}' does not exist (NXDOMAIN)"
        except Exception:
            # Transient DNS timeout shouldn't hard-block if socket resolves below
            pass
    except ImportError:
        pass

    try:
        socket.getaddrinfo(clean_domain, None)
        return True, "DNS host resolved"
    except socket.gaierror:
        return False, f"Recipient domain '{clean_domain}' failed DNS lookup (would bounce)"


class DeliverabilityGuard:
    """Pre-flight spam, bounce, and rate-limit analyzer protecting Gmail sender reputation."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        ledger: EmailSendLedger | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.ledger = ledger or EmailSendLedger(self.config)

    def inspect(
        self,
        *,
        to_email: str,
        subject: str,
        body: str,
        attachment_path: str | Path | None = None,
        allow_followup: bool = False,
        check_mx: bool | None = None,
        enforce_rate_limits: bool = True,
    ) -> DeliverabilityReport:
        cfg = self.config.outreach_email
        warnings: list[str] = []
        blockers: list[str] = []
        risk = 0

        recipient = to_email.strip().lower()
        subj = subject.strip()
        text = body.strip()
        quota = self.ledger.quota_status()

        # 1. Recipient hygiene (bounce & role-address protection)
        if not EMAIL_RE.match(recipient):
            blockers.append(f"Invalid recipient email address: '{to_email}'")
            risk += 50
        else:
            if any(recipient.startswith(p) for p in BLOCKED_ROLE_PREFIXES):
                blockers.append("Cannot send cold outreach to a no-reply/role mailbox.")
                risk += 40
            do_mx = cfg.verify_recipient_domain if check_mx is None else check_mx
            if do_mx:
                domain = recipient.split("@", 1)[1]
                ok_dns, dns_reason = verify_domain_accepts_mail(domain)
                if not ok_dns:
                    blockers.append(dns_reason)
                    risk += 45

        # 2. Rate limits & duplicate protection
        if enforce_rate_limits:
            if quota["sent_today"] >= cfg.max_daily_emails:
                blockers.append(
                    f"Daily outreach limit reached ({quota['sent_today']}/{cfg.max_daily_emails})."
                )
                risk += 35
            if quota["sent_last_hour"] >= cfg.max_hourly_emails:
                blockers.append(
                    f"Hourly burst limit reached ({quota['sent_last_hour']}/{cfg.max_hourly_emails}). Wait before sending more."
                )
                risk += 35
            if quota["cooldown_remaining_sec"] > 0:
                blockers.append(
                    f"Cooldown active: wait {quota['cooldown_remaining_sec']}s between emails to avoid spam triggers."
                )
                risk += 25

        if EMAIL_RE.match(recipient) and not allow_followup:
            if self.ledger.was_recently_emailed(
                recipient, cooldown_days=cfg.duplicate_recipient_cooldown_days
            ):
                blockers.append(
                    f"Already emailed {recipient} within the last {cfg.duplicate_recipient_cooldown_days} days."
                )
                risk += 35

        if cfg.block_identical_body_reuse and EMAIL_RE.match(recipient):
            body_hash = self.ledger.hash_body(subj, text)
            if self.ledger.is_duplicate_body_across_recipients(
                body_hash=body_hash, recipient_email=recipient
            ):
                blockers.append(
                    "Exact same subject/body was already sent to another recipient. Personalize it before sending."
                )
                risk += 35

        # 3. Content & link spam triggers
        if not subj:
            blockers.append("Email subject cannot be empty.")
        if not text:
            blockers.append("Email body cannot be empty.")

        urls = URL_RE.findall(text)
        if len(urls) > cfg.max_links_allowed:
            blockers.append(
                f"Too many links ({len(urls)} > {cfg.max_links_allowed} max) — triggers Gmail spam filters."
            )
            risk += 30
        elif len(urls) == 2:
            warnings.append("Contains 2 links; keeping to 1 link improves Primary Inbox placement.")
            risk += 10

        for u in urls:
            u_low = u.lower()
            if any(sd in u_low for sd in SHORTENER_DOMAINS):
                blockers.append(f"URL shorteners ({u}) are heavily flagged by spam filters.")
                risk += 40

        combined_low = f"{subj}\n{text}".lower()
        for trig in SPAM_TRIGGER_PHRASES:
            if trig in combined_low:
                blockers.append(f"Blocked spam trigger phrase: '{trig}'")
                risk += 30

        ai_hits = [p for p in AI_SLOP_PHRASES if p in combined_low]
        if ai_hits:
            warnings.append(f"Templated AI phrasing detected ({ai_hits[0]}); consider redrafting.")
            risk += 15

        caps_words = re.findall(r"\b[A-Z]{4,}\b", f"{subj} {text}")
        if len(caps_words) >= 3:
            warnings.append("Multiple ALL-CAPS words look promotional to spam filters.")
            risk += 12

        if subj.count("!") > 0 or text.count("!") >= 2:
            warnings.append("Multiple exclamation marks lower inbox deliverability.")
            risk += 10

        words_count = len(re.findall(r"\b\w+\b", text))
        if words_count > 120:
            warnings.append(f"Email is {words_count} words; 50-95 words gets better reply rates.")
            risk += 8

        # 4. Attachment hygiene
        if attachment_path:
            p = Path(attachment_path)
            if p.exists() and p.is_file():
                ext = p.suffix.lower()
                if ext in DANGEROUS_ATTACHMENT_EXTS:
                    blockers.append(f"Attachment type '{ext}' is blocked by Gmail spam/security filters.")
                    risk += 50
                elif p.stat().st_size > 5 * 1024 * 1024:
                    blockers.append("Attachment exceeds 5 MB deliverability limit.")
                    risk += 30
                else:
                    warnings.append(
                        "First-touch cold emails without file attachments often land in Primary Inbox more reliably."
                    )
                    risk += 10

        risk = min(100, risk)
        level = "high" if (blockers or risk >= 50) else ("medium" if risk >= 20 else "low")
        return DeliverabilityReport(
            safe=(len(blockers) == 0),
            risk_score=risk,
            risk_level=level,
            warnings=warnings,
            blockers=blockers,
            quota=quota,
        )


class GmailSender:
    """Sends explicitly approved plain-text RFC-5322 emails via Gmail SSL SMTP (port 465)."""

    def __init__(
        self,
        vault: CredentialsVault | None = None,
        config: AppConfig | None = None,
        ledger: EmailSendLedger | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.vault = vault or CredentialsVault(
            metadata_path=self.config.paths.accounts_metadata,
            profile_id=self.config.profile_id,
        )
        self.ledger = ledger or EmailSendLedger(self.config)
        self.guard = DeliverabilityGuard(config=self.config, ledger=self.ledger)

    @contextmanager
    def _smtp_session(self, sender_email: str, app_password: str) -> Iterator[tuple[Any, int]]:
        """Open authenticated Gmail SMTP via SSL:465 with STARTTLS:587 fallback."""
        secret = "".join(app_password.split())
        if not is_valid_gmail_app_password(secret):
            logger.warning(
                "Saved Gmail credential for %s is %d chars (expected 16 ASCII letters). "
                "Google rejects regular account passwords on SMTP.",
                sender_email,
                len(secret),
            )

        def _auth_error(exc: Exception) -> RuntimeError:
            hint = (
                f"The saved secret is {len(secret)} chars instead of a 16-letter Google App Password. "
                if not is_valid_gmail_app_password(secret)
                else ""
            )
            return RuntimeError(
                f"Gmail SMTP authentication failed for {sender_email}: {exc}. "
                f"{hint}Enable 2-Step Verification on Google, create a 16-letter App Password at "
                "https://myaccount.google.com/apppasswords, and save it in Accounts & Vault."
            )

        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as smtp:
                try:
                    smtp.login(sender_email, secret)
                except (smtplib.SMTPAuthenticationError, smtplib.SMTPServerDisconnected) as exc:
                    raise _auth_error(exc) from exc
                yield smtp, 465
                return
        except RuntimeError:
            raise
        except (OSError, smtplib.SMTPException) as ssl_exc:
            logger.info("SMTP_SSL:465 unavailable (%s); trying STARTTLS:587 fallback.", ssl_exc)

        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.ehlo()
            try:
                smtp.login(sender_email, secret)
            except (smtplib.SMTPAuthenticationError, smtplib.SMTPServerDisconnected) as exc:
                raise _auth_error(exc) from exc
            yield smtp, 587

    def verify_connection(self) -> dict[str, Any]:
        """Verify saved Gmail address and 16-letter App Password against live Gmail SMTP."""
        sender_email = self.vault.get_gmail_address()
        app_password = self.vault.get_gmail_app_password(sender_email)
        if not sender_email or not app_password:
            raise RuntimeError(
                "Gmail App Password is not configured. Save it in Accounts & Vault first."
            )
        format_ok = is_valid_gmail_app_password(app_password)
        with self._smtp_session(sender_email, app_password) as (smtp, port):
            if hasattr(smtp, "noop"):
                smtp.noop()
        return {
            "ok": True,
            "gmail_address": sender_email,
            "port": port,
            "app_password_format_ok": format_ok,
            "message": f"Authenticated cleanly with Gmail SMTP (port {port}) as {sender_email}.",
        }

    def send_email(
        self,
        *,
        to_email: str,
        subject: str,
        body: str,
        attachment_path: str | Path | None = None,
        from_name: str = "",
        allow_followup: bool = False,
        check_mx: bool | None = None,
    ) -> dict[str, Any]:
        report = self.guard.inspect(
            to_email=to_email,
            subject=subject,
            body=body,
            attachment_path=attachment_path,
            allow_followup=allow_followup,
            check_mx=check_mx,
            enforce_rate_limits=True,
        )
        if not report.safe:
            msg_text = "; ".join(report.blockers)
            if any("limit reached" in b.lower() or "cooldown" in b.lower() for b in report.blockers):
                raise RateLimitExceededError(msg_text)
            raise SpamGuardBlockedError(msg_text)

        sender_email = self.vault.get_gmail_address()
        app_password = self.vault.get_gmail_app_password(sender_email)
        if not sender_email or not app_password:
            raise RuntimeError(
                "Gmail App Password is not configured. Save it in Accounts & Vault first."
            )

        recipient = to_email.strip()
        sender_domain = sender_email.split("@", 1)[1] if "@" in sender_email else "gmail.com"

        msg = EmailMessage()
        msg["From"] = f"{from_name} <{sender_email}>" if from_name else sender_email
        msg["To"] = recipient
        msg["Reply-To"] = sender_email
        msg["Subject"] = subject.strip()
        msg["Date"] = formatdate(localtime=True)
        msg["Message-ID"] = make_msgid(domain=sender_domain)
        # Strict plain-text MIME (no HTML trackers / pixels -> maximum Primary Inbox deliverability)
        msg.set_content(body.strip(), subtype="plain", charset="utf-8")

        attached_file = ""
        if attachment_path:
            p = Path(attachment_path)
            if p.exists() and p.is_file():
                ctype, _ = mimetypes.guess_type(str(p))
                maintype, subtype = (ctype or "application/pdf").split("/", 1)
                msg.add_attachment(
                    p.read_bytes(),
                    maintype=maintype,
                    subtype=subtype,
                    filename=p.name,
                )
                attached_file = p.name

        with self._smtp_session(sender_email, app_password) as (smtp, _port):
            smtp.send_message(msg)

        self.ledger.record_send(
            recipient_email=recipient,
            subject=subject,
            body=body,
        )

        return {
            "status": "sent",
            "from": sender_email,
            "to": recipient,
            "subject": subject.strip(),
            "attachment": attached_file,
            "warnings": report.warnings,
            "quota": self.ledger.quota_status(),
        }
