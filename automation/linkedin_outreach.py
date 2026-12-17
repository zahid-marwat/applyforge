"""Anti-bot LinkedIn connection & note automation using persistent Chrome profile cookies."""

from __future__ import annotations

import hashlib
import logging
import random
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Iterator
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from automation.browser_session import (
    BrowserSessionManager,
    detect_linkedin_security_challenge,
)
from core.config import AppConfig, load_app_config, resolve_path
from core.outreach_generator import EmailHumanizer, trim_linkedin_note

if TYPE_CHECKING:
    from playwright.sync_api import Page

logger = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://[^\s<>()]+|www\.[^\s<>()]+", re.I)


class LinkedInRateLimitError(RuntimeError):
    """Raised when hourly, daily, rolling weekly, or cooldown connection caps are reached."""


class LinkedInSafetyBlockedError(ValueError):
    """Raised when LinkedInSafetyGuard flags bot/spam/duplicate risks."""


class LinkedInCheckpointError(RuntimeError):
    """Raised when LinkedIn shows a security verification, login wall, or limit banner."""


class LinkedInSafetyReport(BaseModel):
    safe: bool
    risk_score: int = 0
    risk_level: str = "low"  # low | medium | high
    normalized_profile_url: str = ""
    trimmed_note: str = ""
    warnings: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    quota: dict[str, Any] = Field(default_factory=dict)


def normalize_linkedin_profile_url(raw_url: str) -> str:
    """Validate and canonicalize a personal LinkedIn profile URL (https://www.linkedin.com/in/<slug>)."""
    candidate = (raw_url or "").strip()
    if not candidate:
        return ""
    if not candidate.startswith(("http://", "https://")):
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    host = parsed.netloc.lower()
    if "linkedin.com" not in host:
        return ""
    parts = [seg for seg in parsed.path.split("/") if seg]
    if len(parts) < 2 or parts[0].lower() != "in":
        return ""
    slug = parts[1].strip()
    if not slug or len(slug) > 120:
        return ""
    return f"https://www.linkedin.com/in/{slug}"


def discover_hiring_team_profiles(page: Page) -> list[str]:
    """Extract visible 'Meet the hiring team' LinkedIn profile links from an open job page."""
    found: list[str] = []
    seen: set[str] = set()
    selectors = [
        ".hirer-card__hirer-information a[href*='/in/']",
        ".jobs-poster__name-link[href*='/in/']",
        "section:has-text('Meet the hiring team') a[href*='/in/']",
        "a[href*='linkedin.com/in/']",
    ]
    for sel in selectors:
        try:
            locs = page.locator(sel)
            count = min(locs.count(), 6)
            for idx in range(count):
                href = locs.nth(idx).get_attribute("href") or ""
                norm = normalize_linkedin_profile_url(href)
                if norm and norm not in seen:
                    seen.add(norm)
                    found.append(norm)
        except Exception:
            continue
        if found:
            break
    return found


class LinkedInActionLedger:
    """SQLite telemetry ledger tracking LinkedIn invites, cooldowns, and rolling weekly limits."""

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
                CREATE TABLE IF NOT EXISTS linkedin_action_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_url TEXT NOT NULL,
                    target_name TEXT DEFAULT '',
                    company TEXT DEFAULT '',
                    action_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    note_text TEXT DEFAULT '',
                    note_hash TEXT DEFAULT '',
                    screenshot_path TEXT DEFAULT '',
                    sent_at_ts REAL NOT NULL,
                    sent_date TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_li_log_profile ON linkedin_action_log (profile_url)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_li_log_ts ON linkedin_action_log (sent_at_ts)"
            )
            conn.commit()

    def record_action(
        self,
        *,
        profile_url: str,
        action_type: str,
        status: str,
        note_text: str = "",
        target_name: str = "",
        company: str = "",
        screenshot_path: str = "",
        sent_at_ts: float | None = None,
    ) -> None:
        ts = sent_at_ts if sent_at_ts is not None else time.time()
        sent_date = datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()
        clean_note = note_text.strip()
        note_hash = (
            hashlib.sha256(clean_note.lower().encode("utf-8")).hexdigest() if clean_note else ""
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO linkedin_action_log (
                    profile_url, target_name, company, action_type, status,
                    note_text, note_hash, screenshot_path, sent_at_ts, sent_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_url,
                    target_name,
                    company,
                    action_type,
                    status,
                    clean_note,
                    note_hash,
                    screenshot_path,
                    ts,
                    sent_date,
                ),
            )
            conn.commit()

    def quota_status(self, now_ts: float | None = None) -> dict[str, Any]:
        cfg = self.config.linkedin_safety
        now = now_ts if now_ts is not None else time.time()
        today = datetime.fromtimestamp(now, tz=timezone.utc).date().isoformat()
        one_hour_ago = now - 3600.0
        seven_days_ago = now - (7 * 86400.0)

        with self._connect() as conn:
            sent_today = conn.execute(
                "SELECT COUNT(*) FROM linkedin_action_log WHERE sent_date = ? AND status = 'sent'",
                (today,),
            ).fetchone()[0]
            sent_last_hour = conn.execute(
                "SELECT COUNT(*) FROM linkedin_action_log WHERE sent_at_ts >= ? AND status = 'sent'",
                (one_hour_ago,),
            ).fetchone()[0]
            sent_this_week = conn.execute(
                "SELECT COUNT(*) FROM linkedin_action_log WHERE sent_at_ts >= ? AND status = 'sent'",
                (seven_days_ago,),
            ).fetchone()[0]
            last_row = conn.execute(
                "SELECT sent_at_ts FROM linkedin_action_log WHERE status = 'sent' ORDER BY sent_at_ts DESC LIMIT 1"
            ).fetchone()

        cooldown_remaining = 0
        if last_row and cfg.min_cooldown_seconds > 0:
            elapsed = now - float(last_row[0])
            cooldown_remaining = max(0, int(round(cfg.min_cooldown_seconds - elapsed)))

        local_hour = datetime.fromtimestamp(now).hour
        active_hours_ok = (
            not cfg.enforce_active_hours
            or (cfg.active_hour_start <= local_hour < cfg.active_hour_end)
        )
        return {
            "sent_today": int(sent_today),
            "max_daily_connections": cfg.max_daily_connections,
            "sent_this_week": int(sent_this_week),
            "max_weekly_connections": cfg.max_weekly_connections,
            "sent_last_hour": int(sent_last_hour),
            "max_hourly_connections": cfg.max_hourly_connections,
            "cooldown_remaining_sec": cooldown_remaining,
            "min_cooldown_seconds": cfg.min_cooldown_seconds,
            "max_note_chars": cfg.max_note_chars,
            "active_hours_ok": active_hours_ok,
            "active_window": f"{cfg.active_hour_start:02d}:00-{cfg.active_hour_end:02d}:00",
        }

    def recent_profile_hit(self, profile_url: str, days: int, now_ts: float | None = None) -> bool:
        now = now_ts if now_ts is not None else time.time()
        cutoff = now - (days * 86400.0)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM linkedin_action_log
                WHERE profile_url = ?
                  AND status IN ('sent', 'already_connected')
                  AND sent_at_ts >= ?
                LIMIT 1
                """,
                (profile_url, cutoff),
            ).fetchone()
        return row is not None

    def note_hash_seen(self, note_text: str) -> bool:
        clean_note = note_text.strip()
        if not clean_note:
            return False
        note_hash = hashlib.sha256(clean_note.lower().encode("utf-8")).hexdigest()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM linkedin_action_log WHERE note_hash = ? AND status = 'sent' LIMIT 1",
                (note_hash,),
            ).fetchone()
        return row is not None


class LinkedInSafetyGuard:
    """Validates profile targets, note human-likeness, uniqueness, and bot velocity thresholds."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        ledger: LinkedInActionLedger | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.ledger = ledger or LinkedInActionLedger(self.config)

    def inspect(
        self,
        *,
        profile_url: str,
        note: str,
        enforce_rate_limits: bool = True,
        allow_outside_hours: bool = False,
        now_ts: float | None = None,
    ) -> LinkedInSafetyReport:
        cfg = self.config.linkedin_safety
        warnings: list[str] = []
        blockers: list[str] = []
        risk_score = 0

        norm_url = normalize_linkedin_profile_url(profile_url)
        if not norm_url:
            blockers.append("Invalid LinkedIn profile URL (expected https://www.linkedin.com/in/<slug>).")
            risk_score += 45

        trimmed_note = trim_linkedin_note(note, max_chars=cfg.max_note_chars)
        if note.strip() and len(note.strip()) > cfg.max_note_chars:
            warnings.append(
                f"Note exceeded {cfg.max_note_chars} chars ({len(note.strip())}); cleanly trimmed for LinkedIn."
            )

        if trimmed_note:
            if URL_RE.search(trimmed_note):
                blockers.append("Remove external URLs/links from LinkedIn connection notes (strong spam trigger).")
                risk_score += 35

            audit = EmailHumanizer.audit("LinkedIn note", trimmed_note, trimmed_note)
            for flag in audit.flags:
                if flag.startswith("Too terse"):
                    continue  # LinkedIn connection notes are naturally short (<25 words)
                if flag.startswith(("Job-automation tell:", "Prompt-injection", "AI cliché:")):
                    blockers.append(flag)
                    risk_score += 35
                else:
                    warnings.append(flag)
                    risk_score += 10

            if cfg.block_identical_note_reuse and self.ledger.note_hash_seen(trimmed_note):
                blockers.append("Identical connection note already sent previously; personalize it to avoid spam flagging.")
                risk_score += 30
        else:
            warnings.append("Sending a connection without a tailored note gets fewer acceptances.")
            risk_score += 5

        if norm_url and self.ledger.recent_profile_hit(
            norm_url, days=cfg.duplicate_profile_cooldown_days, now_ts=now_ts
        ):
            blockers.append(
                f"Already connected or sent invite to {norm_url} within {cfg.duplicate_profile_cooldown_days} days."
            )
            risk_score += 40

        quota = self.ledger.quota_status(now_ts=now_ts)
        if enforce_rate_limits:
            if cfg.enforce_active_hours and not allow_outside_hours and not quota["active_hours_ok"]:
                blockers.append(
                    f"Outside human active hours ({quota['active_window']} local) to avoid off-hour bot pattern detection."
                )
                risk_score += 25
            if quota["sent_today"] >= cfg.max_daily_connections:
                blockers.append(
                    f"Daily LinkedIn connection cap reached ({quota['sent_today']}/{cfg.max_daily_connections})."
                )
                risk_score += 40
            if quota["sent_this_week"] >= cfg.max_weekly_connections:
                blockers.append(
                    f"Weekly rolling LinkedIn connection cap reached ({quota['sent_this_week']}/{cfg.max_weekly_connections})."
                )
                risk_score += 50
            if quota["sent_last_hour"] >= cfg.max_hourly_connections:
                blockers.append(
                    f"Hourly burst cap reached ({quota['sent_last_hour']}/{cfg.max_hourly_connections}). Wait for hourly reset."
                )
                risk_score += 35
            if quota["cooldown_remaining_sec"] > 0:
                blockers.append(
                    f"Anti-bot cooldown active: wait {quota['cooldown_remaining_sec']}s before next invite."
                )
                risk_score += 25

        bounded = min(100, risk_score)
        risk_level = "low" if bounded < 25 else ("medium" if bounded < 60 else "high")
        return LinkedInSafetyReport(
            safe=len(blockers) == 0,
            risk_score=bounded,
            risk_level=risk_level,
            normalized_profile_url=norm_url,
            trimmed_note=trimmed_note,
            warnings=warnings,
            blockers=blockers,
            quota=quota,
        )


class LinkedInOutreachAgent:
    """Safely drafts or sends LinkedIn connection notes via authenticated persistent Chrome."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        session: BrowserSessionManager | None = None,
        ledger: LinkedInActionLedger | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.session = session or BrowserSessionManager(config=self.config)
        self.ledger = ledger or LinkedInActionLedger(self.config)
        self.guard = LinkedInSafetyGuard(config=self.config, ledger=self.ledger)

    def send_connection(
        self,
        *,
        profile_url: str,
        note: str,
        target_name: str = "",
        company: str = "",
        send_immediately: bool = False,
        allow_outside_hours: bool = False,
        warm_feed: bool = False,
    ) -> dict[str, Any]:
        """
        Navigate to a LinkedIn member profile inside the persistent Chrome profile,
        simulate organic reading/scrolling, open Connect -> Add a note -> human-type,
        and either pause for visual review (default) or click Send when confirmed.
        """
        report = self.guard.inspect(
            profile_url=profile_url,
            note=note,
            enforce_rate_limits=True,
            allow_outside_hours=allow_outside_hours,
        )
        if not report.safe:
            blocker_text = "; ".join(report.blockers)
            if any("cap reached" in b.lower() or "cooldown active" in b.lower() for b in report.blockers):
                raise LinkedInRateLimitError(blocker_text)
            raise LinkedInSafetyBlockedError(blocker_text)

        cfg = self.config.linkedin_safety
        norm_url = report.normalized_profile_url
        safe_note = report.trimmed_note

        with self.session.open_persistent_context() as context:
            page = self._prepare_guarded_page(
                context=context,
                norm_url=norm_url,
                safe_note=safe_note,
                action_type="connect_note",
                target_name=target_name,
                company=company,
                warm_feed=warm_feed,
                min_dwell=cfg.min_profile_dwell_sec,
                max_dwell=cfg.max_profile_dwell_sec,
            )

            # Skip cleanly if already connected or invitation already pending
            pending_btn = page.locator("button:has-text('Pending')").first
            if pending_btn.count() > 0 and pending_btn.is_visible():
                shot = self.session.capture_screenshot(page, f"linkedin_pending_{target_name or 'profile'}")
                self.ledger.record_action(
                    profile_url=norm_url,
                    action_type="connect_note",
                    status="already_connected",
                    note_text="",
                    target_name=target_name,
                    company=company,
                    screenshot_path=str(shot),
                )
                return {
                    "status": "already_connected",
                    "profile_url": norm_url,
                    "screenshot_path": str(shot),
                    "message": "Invitation already pending or connected; no duplicate request sent.",
                    "quota": self.ledger.quota_status(),
                }

            connect_btn = self._locate_connect_button(page)
            if connect_btn is None:
                shot = self.session.capture_screenshot(page, f"linkedin_no_connect_{target_name or 'profile'}")
                return {
                    "status": "paused_for_review",
                    "profile_url": norm_url,
                    "screenshot_path": str(shot),
                    "message": "Connect button not visible (profile may use Follow-first or require login).",
                    "quota": self.ledger.quota_status(),
                }

            self.session.human_move_and_click(page, connect_btn)
            self.session.human_delay(1.1, 2.2)

            if safe_note:
                add_note_btn = page.locator(
                    "button[aria-label='Add a note'], button:has-text('Add a note')"
                ).first
                if add_note_btn.count() > 0 and add_note_btn.is_visible():
                    self.session.human_move_and_click(page, add_note_btn)
                    self.session.human_delay(0.7, 1.4)

                note_box = page.locator(
                    "textarea[name='message'], textarea#custom-message, div[role='dialog'] textarea"
                ).first
                if note_box.count() > 0 and note_box.is_visible():
                    dom_max = note_box.get_attribute("maxlength")
                    if dom_max and dom_max.isdigit():
                        safe_note = trim_linkedin_note(safe_note, max_chars=min(len(safe_note), int(dom_max)))
                    self.session.human_type(page, note_box, safe_note)
                    self.session.human_delay(0.9, 1.9)

            return self._finalize_linkedin_action(
                page=page,
                norm_url=norm_url,
                safe_note=safe_note,
                action_type="connect_note",
                target_name=target_name,
                company=company,
                send_immediately=send_immediately,
                send_selectors=(
                    "button[aria-label='Send invitation'], button[aria-label='Send now'], "
                    "button:has-text('Send without a note'), button:has-text('Send')"
                ),
                sent_summary=f"Connection invite sent to {norm_url} with randomized anti-bot pacing.",
                paused_summary="Connection note typed & paused for manual review (click Send in Chrome or enable direct confirm).",
            )

    def send_message(
        self,
        *,
        profile_url: str,
        message: str,
        target_name: str = "",
        company: str = "",
        send_immediately: bool = False,
        allow_outside_hours: bool = False,
        warm_feed: bool = False,
    ) -> dict[str, Any]:
        """Safely draft or send a direct LinkedIn Message on a connected/open profile."""
        cfg = self.config.linkedin_safety
        clean_msg = (message or "").strip()
        # Audit direct message using EmailHumanizer + rate/active-hours checks (skipping 200-char connection cap)
        report = self.guard.inspect(
            profile_url=profile_url,
            note=clean_msg[: cfg.max_note_chars] if clean_msg else "",
            enforce_rate_limits=True,
            allow_outside_hours=allow_outside_hours,
        )
        # Allow direct messages even if profile was previously invited >0s ago unless cap/cooldown/AI-slop triggered
        non_dup_blockers = [b for b in report.blockers if "Already connected or sent invite" not in b]
        if non_dup_blockers:
            blocker_text = "; ".join(non_dup_blockers)
            if any("cap reached" in b.lower() or "cooldown active" in b.lower() for b in non_dup_blockers):
                raise LinkedInRateLimitError(blocker_text)
            raise LinkedInSafetyBlockedError(blocker_text)

        norm_url = report.normalized_profile_url
        with self.session.open_persistent_context() as context:
            page = self._prepare_guarded_page(
                context=context,
                norm_url=norm_url,
                safe_note=clean_msg,
                action_type="direct_message",
                target_name=target_name,
                company=company,
                warm_feed=warm_feed,
                min_dwell=cfg.min_profile_dwell_sec,
                max_dwell=cfg.max_profile_dwell_sec,
            )

            msg_btn = page.locator(
                "main button[aria-label^='Message'], main button:has-text('Message')"
            ).first
            if msg_btn.count() == 0 or not msg_btn.is_visible():
                shot = self.session.capture_screenshot(page, f"linkedin_no_msg_{target_name or 'profile'}")
                return {
                    "status": "paused_for_review",
                    "profile_url": norm_url,
                    "screenshot_path": str(shot),
                    "message": "Direct Message button not available (likely requires 1st-degree Connect first).",
                    "quota": self.ledger.quota_status(),
                }

            self.session.human_move_and_click(page, msg_btn)
            self.session.human_delay(1.0, 2.0)

            msg_box = page.locator(
                "div.msg-form__contenteditable[contenteditable='true'], div[role='textbox'][aria-label*='Write a message']"
            ).first
            if msg_box.count() > 0 and msg_box.is_visible() and clean_msg:
                self.session.human_type(page, msg_box, clean_msg)
                self.session.human_delay(0.8, 1.8)

            return self._finalize_linkedin_action(
                page=page,
                norm_url=norm_url,
                safe_note=clean_msg,
                action_type="direct_message",
                target_name=target_name,
                company=company,
                send_immediately=send_immediately,
                send_selectors="button.msg-form__send-button, button[type='submit']:has-text('Send')",
                sent_summary=f"Direct LinkedIn message sent to {norm_url} with anti-bot pacing.",
                paused_summary="Direct LinkedIn message typed & paused in composer for manual review.",
            )

    def _prepare_guarded_page(
        self,
        *,
        context: Any,
        norm_url: str,
        safe_note: str,
        action_type: str,
        target_name: str,
        company: str,
        warm_feed: bool,
        min_dwell: float,
        max_dwell: float,
    ) -> Page:
        page = self.session.new_stealth_page(context)
        if warm_feed:
            page.goto("https://www.linkedin.com/feed/", wait_until="domcontentloaded")
            self.session.human_delay(2.0, 4.2)
            challenge = detect_linkedin_security_challenge(page)
            if challenge:
                shot = self.session.capture_screenshot(page, "linkedin_checkpoint_feed")
                self.ledger.record_action(
                    profile_url=norm_url,
                    action_type=action_type,
                    status="blocked_checkpoint",
                    note_text=safe_note,
                    target_name=target_name,
                    company=company,
                    screenshot_path=str(shot),
                )
                raise LinkedInCheckpointError(challenge)
            self.session.human_scroll(page, down_px=random.randint(300, 620), steps=3)
            self.session.human_delay(1.4, 2.8)

        page.goto(norm_url, wait_until="domcontentloaded")
        self.session.human_delay(min_dwell, max_dwell)

        challenge = detect_linkedin_security_challenge(page)
        if challenge:
            shot = self.session.capture_screenshot(page, f"linkedin_checkpoint_{target_name or 'profile'}")
            self.ledger.record_action(
                profile_url=norm_url,
                action_type=action_type,
                status="blocked_checkpoint",
                note_text=safe_note,
                target_name=target_name,
                company=company,
                screenshot_path=str(shot),
            )
            raise LinkedInCheckpointError(challenge)

        # Organic profile reading behavior
        self.session.human_scroll(page, down_px=random.randint(420, 760), steps=random.randint(3, 5))
        self.session.human_delay(1.1, 2.5)
        self.session.human_scroll(page, down_px=-random.randint(380, 700), steps=3)
        self.session.human_delay(0.8, 1.8)
        return page

    def _finalize_linkedin_action(
        self,
        *,
        page: Page,
        norm_url: str,
        safe_note: str,
        action_type: str,
        target_name: str,
        company: str,
        send_immediately: bool,
        send_selectors: str,
        sent_summary: str,
        paused_summary: str,
    ) -> dict[str, Any]:
        shot = self.session.capture_screenshot(page, f"linkedin_{action_type}_{target_name or 'profile'}")
        if not send_immediately:
            self.ledger.record_action(
                profile_url=norm_url,
                action_type=action_type,
                status="drafted_paused",
                note_text=safe_note,
                target_name=target_name,
                company=company,
                screenshot_path=str(shot),
            )
            return {
                "status": "drafted_paused",
                "profile_url": norm_url,
                "note": safe_note,
                "screenshot_path": str(shot),
                "message": paused_summary,
                "quota": self.ledger.quota_status(),
            }

        send_btn = page.locator(send_selectors).first
        if send_btn.count() > 0 and send_btn.is_visible() and send_btn.is_enabled():
            self.session.human_delay(0.8, 1.7)
            self.session.human_move_and_click(page, send_btn)
            self.session.human_delay(1.8, 3.4)

            post_challenge = detect_linkedin_security_challenge(page)
            if post_challenge:
                self.ledger.record_action(
                    profile_url=norm_url,
                    action_type=action_type,
                    status="blocked_checkpoint",
                    note_text=safe_note,
                    target_name=target_name,
                    company=company,
                    screenshot_path=str(shot),
                )
                raise LinkedInCheckpointError(post_challenge)

            self.ledger.record_action(
                profile_url=norm_url,
                action_type=action_type,
                status="sent",
                note_text=safe_note,
                target_name=target_name,
                company=company,
                screenshot_path=str(shot),
            )
            return {
                "status": "sent",
                "profile_url": norm_url,
                "note": safe_note,
                "screenshot_path": str(shot),
                "message": sent_summary,
                "quota": self.ledger.quota_status(),
            }

        return {
            "status": "paused_for_review",
            "profile_url": norm_url,
            "note": safe_note,
            "screenshot_path": str(shot),
            "message": "Send button unavailable; left dialog ready for manual inspection.",
            "quota": self.ledger.quota_status(),
        }

    def _locate_connect_button(self, page: Page) -> Any | None:
        direct_selectors = [
            "main button[aria-label*='Invite'][aria-label*='connect']",
            "button.pvs-profile-actions__action:has-text('Connect')",
            "main button:has-text('Connect')",
        ]
        for sel in direct_selectors:
            loc = page.locator(sel).first
            try:
                if loc.count() > 0 and loc.is_visible():
                    return loc
            except Exception:
                continue

        more_btn = page.locator("main button[aria-label='More actions'], main button:has-text('More')").first
        try:
            if more_btn.count() > 0 and more_btn.is_visible():
                self.session.human_move_and_click(page, more_btn)
                self.session.human_delay(0.6, 1.3)
                dropdown_connect = page.locator(
                    "div[role='menu'] div[role='button']:has-text('Connect'), div.artdeco-dropdown__content span:has-text('Connect')"
                ).first
                if dropdown_connect.count() > 0 and dropdown_connect.is_visible():
                    return dropdown_connect
        except Exception:
            pass
        return None
