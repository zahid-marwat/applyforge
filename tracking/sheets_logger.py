"""SQLite deduplication state store + Google Sheets tracker with automatic CSV fallback."""

from __future__ import annotations

import csv
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from core.config import AppConfig, load_app_config, resolve_path
from core.models import ApplicationRecord, ApplicationStatus, JobPosting

logger = logging.getLogger(__name__)

SHEET_HEADERS: list[str] = [
    "updated_at",
    "company",
    "title",
    "portal",
    "location",
    "status",
    "llm_fit_score",
    "baseline_ats_score",
    "tailored_ats_score",
    "requisition_id",
    "company_role_hash",
    "normalized_url",
    "pdf_path",
    "outreach_path",
    "screenshot_path",
    "notes",
]


class ApplicationTracker:
    """
    Persists all discovered, filtered, tailored, and submitted applications.
    Enforces strict SQLite deduplication on (normalized_url, requisition_id, company_role_hash)
    and syncs telemetry to Google Sheets with automatic CSV fallback.
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_app_config()
        self.db_path = resolve_path(self.config.paths.database)
        self.csv_path = resolve_path(self.config.paths.csv_fallback_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._worksheet: Any = None
        self._sheets_attempted = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS applications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    normalized_url TEXT NOT NULL UNIQUE,
                    requisition_id TEXT,
                    company_role_hash TEXT NOT NULL UNIQUE,
                    company TEXT NOT NULL,
                    title TEXT NOT NULL,
                    portal TEXT NOT NULL,
                    location TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    llm_fit_score REAL DEFAULT 0.0,
                    baseline_ats_score REAL DEFAULT 0.0,
                    tailored_ats_score REAL DEFAULT 0.0,
                    pdf_path TEXT DEFAULT '',
                    outreach_path TEXT DEFAULT '',
                    screenshot_path TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_portal_requisition
                ON applications (portal, requisition_id)
                WHERE requisition_id IS NOT NULL AND requisition_id != ''
                """
            )
            conn.commit()

    def is_duplicate(self, job: JobPosting) -> bool:
        """Return True if URL, requisition_id, or company_role_hash already exists."""
        with self._connect() as conn:
            if job.requisition_id:
                row = conn.execute(
                    """
                    SELECT 1 FROM applications
                    WHERE normalized_url = ?
                       OR company_role_hash = ?
                       OR (portal = ? AND requisition_id = ?)
                    LIMIT 1
                    """,
                    (
                        job.normalized_url,
                        job.company_role_hash,
                        job.portal.value,
                        job.requisition_id,
                    ),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT 1 FROM applications
                    WHERE normalized_url = ? OR company_role_hash = ?
                    LIMIT 1
                    """,
                    (job.normalized_url, job.company_role_hash),
                ).fetchone()
            return row is not None

    def count_submitted_today(self) -> int:
        """Count applications submitted on the current UTC date for daily rate limiting."""
        today_prefix = datetime.now(timezone.utc).date().isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM applications
                WHERE status = ? AND updated_at LIKE ?
                """,
                (ApplicationStatus.SUBMITTED.value, f"{today_prefix}%"),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def upsert_record(self, record: ApplicationRecord, sync_remote: bool = True) -> ApplicationRecord:
        """Insert or update an application record in SQLite, CSV backup, and Google Sheets."""
        now_iso = datetime.now(timezone.utc).isoformat()
        record.updated_at = now_iso

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, created_at FROM applications WHERE normalized_url = ? OR company_role_hash = ?",
                (record.normalized_url, record.company_role_hash),
            ).fetchone()

            if existing:
                record.created_at = existing["created_at"]
                conn.execute(
                    """
                    UPDATE applications SET
                        url = ?, requisition_id = ?, company = ?, title = ?, portal = ?,
                        location = ?, status = ?, llm_fit_score = ?, baseline_ats_score = ?,
                        tailored_ats_score = ?, pdf_path = ?, outreach_path = ?,
                        screenshot_path = ?, notes = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        record.url,
                        record.requisition_id,
                        record.company,
                        record.title,
                        record.portal,
                        record.location,
                        record.status.value,
                        record.llm_fit_score,
                        record.baseline_ats_score,
                        record.tailored_ats_score,
                        record.pdf_path,
                        record.outreach_path,
                        record.screenshot_path,
                        record.notes,
                        record.updated_at,
                        existing["id"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO applications (
                        url, normalized_url, requisition_id, company_role_hash, company, title,
                        portal, location, status, llm_fit_score, baseline_ats_score,
                        tailored_ats_score, pdf_path, outreach_path, screenshot_path, notes,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.url,
                        record.normalized_url,
                        record.requisition_id,
                        record.company_role_hash,
                        record.company,
                        record.title,
                        record.portal,
                        record.location,
                        record.status.value,
                        record.llm_fit_score,
                        record.baseline_ats_score,
                        record.tailored_ats_score,
                        record.pdf_path,
                        record.outreach_path,
                        record.screenshot_path,
                        record.notes,
                        record.created_at,
                        record.updated_at,
                    ),
                )
            conn.commit()

        if sync_remote:
            self.sync_outputs(record)
        return record

    def list_records(self, status: ApplicationStatus | None = None) -> list[ApplicationRecord]:
        with self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM applications WHERE status = ? ORDER BY updated_at DESC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM applications ORDER BY updated_at DESC"
                ).fetchall()

        return [
            ApplicationRecord(
                job_id=str(r["id"]),
                url=r["url"],
                normalized_url=r["normalized_url"],
                requisition_id=r["requisition_id"],
                company_role_hash=r["company_role_hash"],
                company=r["company"],
                title=r["title"],
                portal=r["portal"],
                location=r["location"] or "",
                status=ApplicationStatus(r["status"]),
                llm_fit_score=float(r["llm_fit_score"] or 0.0),
                baseline_ats_score=float(r["baseline_ats_score"] or 0.0),
                tailored_ats_score=float(r["tailored_ats_score"] or 0.0),
                pdf_path=r["pdf_path"] or "",
                outreach_path=r["outreach_path"] or "",
                screenshot_path=r["screenshot_path"] or "",
                notes=r["notes"] or "",
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def _get_worksheet(self) -> Any:
        """Lazily authenticate with Google Sheets via service_account or OAuth."""
        if self._sheets_attempted:
            return self._worksheet
        self._sheets_attempted = True

        if not self.config.tracking.enable_google_sheets:
            return None
        sheet_id = (self.config.env.google_sheet_id or "").strip()
        if not sheet_id:
            logger.info("GOOGLE_SHEET_ID not configured; using local CSV fallback (%s).", self.csv_path)
            return None

        try:
            import gspread

            mode = self.config.env.google_auth_mode.lower()
            if mode == "oauth":
                client_file = resolve_path(self.config.env.google_oauth_client_file)
                token_file = resolve_path(self.config.env.google_oauth_token_file)
                if not client_file.exists():
                    logger.info("OAuth client file missing (%s); using CSV fallback.", client_file)
                    return None
                gc = gspread.oauth(
                    credentials_filename=str(client_file),
                    authorized_user_filename=str(token_file),
                )
            else:
                sa_file = resolve_path(self.config.env.google_service_account_file)
                if not sa_file.exists():
                    logger.info("Service account JSON missing (%s); using CSV fallback.", sa_file)
                    return None
                gc = gspread.service_account(filename=str(sa_file))

            spreadsheet = gc.open_by_key(sheet_id)
            ws_name = self.config.tracking.worksheet_name or "Applications"
            try:
                ws = spreadsheet.worksheet(ws_name)
            except gspread.WorksheetNotFound:
                ws = spreadsheet.add_worksheet(title=ws_name, rows=1000, cols=len(SHEET_HEADERS))
                ws.append_row(SHEET_HEADERS)

            existing_headers = ws.row_values(1)
            if not existing_headers:
                ws.append_row(SHEET_HEADERS)
            self._worksheet = ws
            return ws
        except Exception as exc:
            logger.warning("Google Sheets unavailable (%s); falling back to CSV.", exc)
            return None

    @staticmethod
    def _record_to_row(record: ApplicationRecord) -> list[Any]:
        return [
            record.updated_at,
            record.company,
            record.title,
            record.portal,
            record.location,
            record.status.value,
            record.llm_fit_score,
            record.baseline_ats_score,
            record.tailored_ats_score,
            record.requisition_id or "",
            record.company_role_hash,
            record.normalized_url,
            record.pdf_path,
            record.outreach_path,
            record.screenshot_path,
            record.notes,
        ]

    def write_csv_snapshot(self) -> Path:
        """Write full deduplicated SQLite state to CSV."""
        records = self.list_records()
        with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(SHEET_HEADERS)
            for rec in records:
                writer.writerow(self._record_to_row(rec))
        return self.csv_path

    def sync_outputs(self, record: ApplicationRecord) -> None:
        """Sync updated record to Google Sheets (if configured) and CSV backup."""
        ws = self._get_worksheet()
        if ws is not None:
            try:
                row_values = self._record_to_row(record)
                cell = ws.find(record.company_role_hash, in_column=11)
                if cell:
                    ws.update(f"A{cell.row}:P{cell.row}", [row_values])
                else:
                    ws.append_row(row_values, value_input_option="USER_ENTERED")
            except Exception as exc:
                logger.warning("Failed to update Google Sheet (%s); CSV remains authoritative.", exc)

        if self.config.tracking.always_write_csv_backup or ws is None:
            self.write_csv_snapshot()
