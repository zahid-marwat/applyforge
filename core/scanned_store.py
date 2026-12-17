"""Shared profile-isolated persistence helpers for the Scanned Jobs Review List."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from core.config import ROOT_DIR
from core.models import ApplicationRecord, ApplicationStatus, JobPosting
from core.outreach_generator import extract_linkedin_profile_urls, extract_recruiter_emails
from core.profiles import ProfileManager
from core.relevance_filter import parse_posted_age_days


_HOST_SAFEGUARDS: dict[str, tuple[str, str, str]] = {
    "lever": (
        "warning",
        "Lever: Manual Click Required",
        "ApplyForge auto-fills fields, then pauses so you can click Submit (Lever blocks scripted submit clicks).",
    ),
    "amazon_jobs": (
        "info",
        "Amazon: Sign-In Required",
        "Amazon asks you to sign in to your amazon.jobs account to finish submitting.",
    ),
    "darwinbox": (
        "danger",
        "Darwinbox: Bot Protection",
        "Darwinbox frequently blocks automated browsers; apply directly in your normal Chrome session.",
    ),
    "linkedin": (
        "info",
        "LinkedIn: Own Chrome + Daily Cap",
        "Runs in your signed-in persistent Chrome profile under anti-bot rate caps.",
    ),
    "naukri": (
        "info",
        "Naukri: Own Chrome + Daily Cap",
        "Run in your authenticated Chrome profile under strict daily velocity caps.",
    ),
}


def evaluate_job_advisories(
    *,
    portal: str,
    url: str = "",
    posted_at: str | None = None,
) -> dict[str, Any]:
    """Compute host-specific apply safeguards and LinkedIn/posting staleness ('Likely Closed') advisories."""
    norm_portal = (portal or "").strip().lower()
    low_url = (url or "").lower()
    if "lever.co" in low_url:
        norm_portal = "lever"
    elif "amazon.jobs" in low_url:
        norm_portal = "amazon_jobs"
    elif "darwinbox." in low_url:
        norm_portal = "darwinbox"
    elif "linkedin.com" in low_url:
        norm_portal = "linkedin"
    elif "naukri.com" in low_url:
        norm_portal = "naukri"

    sg = _HOST_SAFEGUARDS.get(norm_portal)
    age_days = parse_posted_age_days(posted_at)
    likely_closed = False
    stale_badge = ""
    if age_days is not None:
        if norm_portal == "linkedin" and age_days > 7.0:
            likely_closed = True
            stale_badge = (
                f"Likely Closed ({int(age_days)}d old on LinkedIn)"
                if age_days <= 30.0
                else f"Likely Closed ({int(age_days)}d old)"
            )
        elif age_days > 30.0:
            likely_closed = True
            stale_badge = f"Stale Posting ({int(age_days)}d old)"

    return {
        "safeguard_level": sg[0] if sg else "",
        "safeguard_badge": sg[1] if sg else "",
        "safeguard_message": sg[2] if sg else "",
        "age_days": round(age_days, 1) if age_days is not None else None,
        "likely_closed": likely_closed,
        "stale_badge": stale_badge,
    }


def scanned_jobs_path(profile_id: str, *, root_dir: Path | None = None) -> Path:
    base_root = root_dir or ROOT_DIR
    return ProfileManager(root_dir=base_root).get_profile_paths(profile_id)["scanned_jobs"]


def read_scanned_jobs(profile_id: str, *, root_dir: Path | None = None) -> list[dict[str, Any]]:
    s_path = scanned_jobs_path(profile_id, root_dir=root_dir)
    if not s_path.exists():
        return []
    try:
        raw = json.loads(s_path.read_text(encoding="utf-8"))
        return [item for item in raw if isinstance(item, dict) and item.get("url")] if isinstance(raw, list) else []
    except Exception:
        return []


def write_scanned_jobs(
    profile_id: str,
    items: list[dict[str, Any]],
    *,
    root_dir: Path | None = None,
) -> None:
    s_path = scanned_jobs_path(profile_id, root_dir=root_dir)
    s_path.parent.mkdir(parents=True, exist_ok=True)
    s_path.write_text(json.dumps(items[:300], indent=2), encoding="utf-8")


def build_scanned_review_item(
    *,
    job: JobPosting,
    record: ApplicationRecord,
    passed_rules: bool,
    review_state: str = "PENDING",
    match_percent: int = 0,
    match_reasons: list[str] | None = None,
) -> dict[str, Any]:
    desc_full = (job.description or "").strip()[:6000]
    emails = extract_recruiter_emails(desc_full)
    li_urls = extract_linkedin_profile_urls(desc_full)
    data = record.model_dump()
    data["description"] = desc_full
    data["description_snippet"] = (desc_full[:260] + "...") if len(desc_full) > 260 else desc_full
    data["recruiter_email"] = emails[0] if emails else ""
    data["linkedin_profile_url"] = li_urls[0] if li_urls else ""
    data["passed_rules"] = passed_rules
    data["review_state"] = review_state
    data["posted_at"] = job.posted_at or ""
    data["scanned_at"] = datetime.now(timezone.utc).isoformat()
    data["match_percent"] = match_percent
    data["match_reasons"] = list(match_reasons or [])
    data["advisories"] = evaluate_job_advisories(
        portal=job.portal.value,
        url=job.url,
        posted_at=job.posted_at,
    )
    return data


def record_to_review_item(record: ApplicationRecord) -> dict[str, Any]:
    data = record.model_dump()
    data.setdefault("description", "")
    data.setdefault("description_snippet", "")
    data.setdefault("recruiter_email", "")
    data.setdefault("linkedin_profile_url", "")
    data["passed_rules"] = record.status != ApplicationStatus.FILTERED_OUT
    data["review_state"] = "PENDING"
    data.setdefault("posted_at", "")
    data["scanned_at"] = record.updated_at or datetime.now(timezone.utc).isoformat()
    data["match_percent"] = int(round(record.llm_fit_score * 10)) if record.llm_fit_score else 0
    data["match_reasons"] = []
    data["advisories"] = evaluate_job_advisories(
        portal=record.portal,
        url=record.url,
        posted_at="",
    )
    return data


def enrich_review_item(item: dict[str, Any]) -> dict[str, Any]:
    """Ensure older cached review entries always carry fresh host safeguards and stale badges."""
    if not item.get("advisories"):
        item["advisories"] = evaluate_job_advisories(
            portal=str(item.get("portal") or ""),
            url=str(item.get("url") or ""),
            posted_at=str(item.get("posted_at") or ""),
        )
    if "match_percent" not in item:
        fit = float(item.get("llm_fit_score") or 0.0)
        item["match_percent"] = int(round(fit * 10)) if fit else 0
    item.setdefault("match_reasons", [])
    return item


def upsert_scanned_jobs(
    profile_id: str,
    new_entries: list[dict[str, Any]],
    *,
    root_dir: Path | None = None,
) -> list[dict[str, Any]]:
    existing = read_scanned_jobs(profile_id, root_dir=root_dir)
    by_key: dict[str, dict[str, Any]] = {}
    ordered_keys: list[str] = []
    # Put freshest scanned items at the top while keeping prior manual review decisions
    for entry in [*new_entries, *existing]:
        key = str(entry.get("normalized_url") or entry.get("url") or "").strip().rstrip("/")
        if not key:
            continue
        if key not in by_key:
            by_key[key] = entry
            ordered_keys.append(key)
        else:
            prev = by_key[key]
            if prev.get("review_state") == "PENDING" and entry.get("review_state") in {"QUEUED", "SKIPPED"}:
                prev["review_state"] = entry["review_state"]
            if not prev.get("description") and entry.get("description"):
                prev["description"] = entry["description"]
                prev["description_snippet"] = entry.get("description_snippet", "")
    merged = [by_key[k] for k in ordered_keys]
    if new_entries:
        write_scanned_jobs(profile_id, merged, root_dir=root_dir)
    return merged


def bootstrap_scanned_jobs_from_tracker(
    profile_id: str,
    tracker: Any,
    *,
    only_if_missing: bool = True,
    root_dir: Path | None = None,
) -> list[dict[str, Any]]:
    s_path = scanned_jobs_path(profile_id, root_dir=root_dir)
    if only_if_missing and s_path.exists():
        return read_scanned_jobs(profile_id, root_dir=root_dir)
    records = [
        record_to_review_item(rec)
        for rec in tracker.list_records()
        if rec.status in {ApplicationStatus.DISCOVERED, ApplicationStatus.FILTERED_OUT}
    ]
    if not records:
        return read_scanned_jobs(profile_id, root_dir=root_dir)
    return upsert_scanned_jobs(profile_id, records, root_dir=root_dir)
