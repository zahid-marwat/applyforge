"""FastAPI local web GUI server for ApplyForge."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from automation.linkedin_outreach import (
    LinkedInActionLedger,
    LinkedInCheckpointError,
    LinkedInOutreachAgent,
    LinkedInRateLimitError,
    LinkedInSafetyBlockedError,
    LinkedInSafetyGuard,
)
from core.ats_scorer import ATSScorer
from core.config import (
    ROOT_DIR,
    load_app_config,
    load_canonical_resume,
    load_filter_rules,
    resolve_path,
)
from core.credentials_vault import CredentialsVault
from core.email_sender import (
    DeliverabilityGuard,
    EmailSendLedger,
    GmailSender,
    RateLimitExceededError,
    SpamGuardBlockedError,
)
from core.fact_verifier import FactVerifier
from core.job_discovery import JobDiscoveryService, detect_portal
from core.llm_client import StrataLLMClient, discover_local_qwen4_weights
from core.models import (
    ApplicationRecord,
    ApplicationStatus,
    CanonicalResume,
    JobPosting,
    PortalType,
)
from core.outreach_generator import (
    OutreachGenerator,
    extract_linkedin_profile_urls,
    extract_recruiter_emails,
)
from core.pdf_generator import PDFGenerator
from core.relevance_filter import RelevanceFilter
from core.remote_access import (
    SESSION_COOKIE_NAME,
    RemoteAuthManager,
    RemoteSocketHub,
    build_remote_urls,
    toggle_tailscale_serve,
)
from core.tailor import ResumeTailor
from tracking.sheets_logger import ApplicationTracker

logger = logging.getLogger(__name__)

UI_DIR = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(UI_DIR / "templates"))

app = FastAPI(title="ApplyForge Control Center", version="0.1.0")
SOCKET_HUB = RemoteSocketHub()
_AUTH_MANAGERS: dict[str, RemoteAuthManager] = {}
_STATE_REV = 0


def _bump_state_rev() -> int:
    global _STATE_REV
    _STATE_REV += 1
    return _STATE_REV


def _get_auth_manager(cfg: Any) -> RemoteAuthManager:
    auth_path = resolve_path(cfg.remote_access.auth_state_file)
    key = str(auth_path)
    if key not in _AUTH_MANAGERS:
        _AUTH_MANAGERS[key] = RemoteAuthManager(
            state_path=auth_path,
            session_ttl_hours=cfg.remote_access.session_ttl_hours,
        )
    return _AUTH_MANAGERS[key]


_PAIR_HTML = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ApplyForge Mobile Pairing</title>
<style>
  body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;padding:16px}
  .box{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:24px;max-width:380px;width:100%}
  h1{font-size:18px;margin:0 0 8px} p{font-size:13px;color:#94a3b8;margin:0 0 14px}
  input,button{width:100%;box-sizing:border-box;padding:11px;border-radius:8px;font-size:14px}
  input{background:#0f172a;color:#e2e8f0;border:1px solid #334155;margin-bottom:10px}
  button{background:#3b82f6;color:#fff;border:none;font-weight:600;cursor:pointer}
  .err{color:#fca5a5;font-size:12px;margin-top:8px}
</style></head>
<body><div class="box">
  <h1>ApplyForge Remote Socket</h1>
  <p>Enter your pairing token or open the mobile pairing URL from your desktop UI.</p>
  <input id="tok" type="password" placeholder="Pairing token..." autocomplete="off" />
  <button onclick="pair()">Connect Secure Session</button>
  <div id="err" class="err"></div>
</div>
<script>
async function pair(){
  const r = await fetch('/api/remote/pair',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:document.getElementById('tok').value.trim()})});
  if(r.ok){location.href='/';}else{const d=await r.json();document.getElementById('err').textContent=d.detail||'Invalid token';}
}
</script></body></html>"""


@app.middleware("http")
async def remote_auth_middleware(request: Request, call_next: Any):
    if request.url.path == "/api/remote/pair":
        return await call_next(request)

    cfg = load_app_config()
    auth = _get_auth_manager(cfg)
    client_host = request.client.host if request.client else None
    authorized, issue_cookie = auth.authorize_request(
        client_host=client_host,
        headers=request.headers,
        cookies=request.cookies,
        query_params=request.query_params,
        require_token_on_localhost=cfg.remote_access.require_token_on_localhost,
    )
    if not authorized:
        if request.url.path.startswith("/api/"):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized remote session. Pair via mobile link first."},
            )
        return HTMLResponse(content=_PAIR_HTML, status_code=401)

    response = await call_next(request)
    if issue_cookie:
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=auth.create_session_cookie(),
            httponly=True,
            samesite="lax",
            secure=(request.url.scheme == "https"),
            max_age=auth.session_ttl_seconds,
        )
    return response


class TailorJobRequest(BaseModel):
    url: str = ""
    company: str = ""
    title: str = ""
    location: str = "Remote"
    description: str = ""
    use_llm: bool = True
    email_angle: str = "hiring_manager"
    recipient_name: str = ""


class CraftEmailRequest(BaseModel):
    company: str = ""
    title: str = ""
    location: str = "Remote"
    description: str = ""
    email_angle: str = "hiring_manager"
    recipient_name: str = ""
    use_llm: bool = True


class StatusUpdateRequest(BaseModel):
    normalized_url: str
    status: ApplicationStatus
    notes: str | None = None


class ConfigSaveRequest(BaseModel):
    content: str


class UrlQueueJobInput(BaseModel):
    url: str
    company: str = ""
    title: str = ""
    location: str = "Remote"
    description: str = ""
    recruiter_email: str = ""
    linkedin_profile_url: str = ""
    keep: bool = True


class UrlQueueAddRequest(BaseModel):
    urls: list[str] = Field(default_factory=list)
    items: list[UrlQueueJobInput] = Field(default_factory=list)


class UrlQueueToggleRequest(BaseModel):
    url: str
    keep: bool | None = None
    remove: bool = False


class UrlQueueStartApplyRequest(BaseModel):
    use_llm: bool = True
    email_angle: str = "hiring_manager"
    recipient_name: str = ""
    launch_browser_apply: bool = False
    cold_email: bool | None = None
    cold_email_auto_send: bool | None = None
    portal_fill: bool | None = None
    linkedin_connect: bool | None = None
    linkedin_message: bool | None = None


class GmailVaultRequest(BaseModel):
    gmail_address: str
    app_password: str


class GeminiVaultRequest(BaseModel):
    api_key: str


class SendEmailRequest(BaseModel):
    to_email: str
    subject: str
    body: str
    attachment_path: str | None = None
    allow_followup: bool = False


class DeliverabilityCheckRequest(BaseModel):
    to_email: str = ""
    subject: str = ""
    body: str = ""
    attachment_path: str | None = None
    allow_followup: bool = False


class LinkedInCheckRequest(BaseModel):
    profile_url: str = ""
    note: str = ""
    allow_outside_hours: bool = False


class LinkedInConnectRequest(BaseModel):
    profile_url: str
    note: str = ""
    target_name: str = ""
    company: str = ""
    send_immediately: bool = False
    allow_outside_hours: bool = False
    warm_feed: bool = True


class LinkedInMessageRequest(BaseModel):
    profile_url: str
    message: str = ""
    target_name: str = ""
    company: str = ""
    send_immediately: bool = False
    allow_outside_hours: bool = False
    warm_feed: bool = True


class ApplyPortalRequest(BaseModel):
    url: str = ""
    auto_submit: bool = False


class ControlsUpdateRequest(BaseModel):
    strata_routing_mode: str | None = None
    strict_fact_verification: bool | None = None
    execution_mode: str | None = None
    use_stealth: bool | None = None
    screenshot_before_submit: bool | None = None
    max_daily_applications: int | None = None
    auto_submit_min_ats_score: float | None = None
    linkedin_enforce_active_hours: bool | None = None
    linkedin_review_before_send: bool | None = None
    linkedin_block_identical_note_reuse: bool | None = None
    linkedin_max_daily_connections: int | None = None
    linkedin_max_weekly_connections: int | None = None
    linkedin_max_hourly_connections: int | None = None
    linkedin_min_cooldown_seconds: int | None = None
    email_block_identical_body_reuse: bool | None = None
    email_verify_recipient_domain: bool | None = None
    email_max_daily: int | None = None
    email_max_hourly: int | None = None
    email_min_cooldown_seconds: int | None = None
    enable_google_sheets: bool | None = None
    always_write_csv_backup: bool | None = None
    enabled_sources: list[str] | None = None
    apply_cold_email: bool | None = None
    apply_cold_email_auto_send: bool | None = None
    apply_portal_fill: bool | None = None
    apply_linkedin_connect: bool | None = None
    apply_linkedin_message: bool | None = None


def _build_services():
    if hasattr(load_app_config, "cache_clear"):
        load_app_config.cache_clear()
    cfg = load_app_config()
    canonical = load_canonical_resume()
    rules = load_filter_rules()
    llm_client = StrataLLMClient(cfg)
    tracker = ApplicationTracker(cfg)
    discovery = JobDiscoveryService(cfg)
    relevance = RelevanceFilter(config=cfg, rules=rules, llm_client=llm_client)
    ats_scorer = ATSScorer(llm_client)
    tailor_engine = ResumeTailor(config=cfg, llm_client=llm_client, ats_scorer=ats_scorer)
    pdf_gen = PDFGenerator(cfg)
    outreach_gen = OutreachGenerator(config=cfg, llm_client=llm_client)
    vault = CredentialsVault()
    return {
        "cfg": cfg,
        "canonical": canonical,
        "rules": rules,
        "llm_client": llm_client,
        "tracker": tracker,
        "discovery": discovery,
        "relevance": relevance,
        "ats_scorer": ats_scorer,
        "tailor_engine": tailor_engine,
        "pdf_gen": pdf_gen,
        "outreach_gen": outreach_gen,
        "vault": vault,
    }


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(request, "dashboard.html")


@app.get("/api/system/status")
def system_status() -> dict[str, Any]:
    svc = _build_services()
    cfg = svc["cfg"]
    canonical = svc["canonical"]
    llm: StrataLLMClient = svc["llm_client"]
    tracker: ApplicationTracker = svc["tracker"]
    weights = discover_local_qwen4_weights(cfg.env.local_model_path)

    strata_online = llm._http_endpoint_reachable(cfg.env.local_llm_base_url)
    submitted_today = tracker.count_submitted_today()
    records = tracker.list_records()

    return {
        "candidate_name": canonical.personal.get("full_name", "Candidate"),
        "headline": canonical.summary.get("headline", ""),
        "experience_count": len(canonical.experience),
        "projects_count": len(canonical.projects),
        "skills_count": len(canonical.all_canonical_skills()),
        "strata": {
            "routing_mode": cfg.llm.strata_routing_mode,
            "base_url": cfg.env.local_llm_base_url,
            "model": cfg.env.local_llm_model,
            "server_online": strata_online,
            "weights_format": weights.format,
            "weights_complete": weights.is_complete,
            "missing_shards": weights.missing_shards,
            "primary_file": weights.primary_file.name if weights.primary_file else None,
        },
        "gemini": {
            "configured": llm._has_gemini_key(),
            "model": cfg.env.gemini_model,
            "fast_model": cfg.env.gemini_fast_model,
        },
        "automation": {
            "execution_mode": cfg.automation.execution_mode,
            "submitted_today": submitted_today,
            "max_daily_applications": cfg.automation.max_daily_applications,
        },
        "counts": {
            "total_tracked": len(records),
            "tailored": sum(1 for r in records if r.status == ApplicationStatus.TAILORED),
            "submitted": sum(1 for r in records if r.status == ApplicationStatus.SUBMITTED),
            "filtered_out": sum(1 for r in records if r.status == ApplicationStatus.FILTERED_OUT),
        },
        "accounts": {
            **svc["vault"].status(),
            "email_quota": EmailSendLedger(cfg).quota_status(),
            "linkedin_quota": LinkedInActionLedger(cfg).quota_status(),
        },
    }


@app.get("/api/applications")
def list_applications(status: str | None = None) -> dict[str, Any]:
    svc = _build_services()
    tracker: ApplicationTracker = svc["tracker"]
    filter_status = ApplicationStatus(status) if status else None
    records = tracker.list_records(status=filter_status)
    output_root = (ROOT_DIR / "output").resolve()

    def _to_file_url(raw_path: str) -> str:
        if not raw_path:
            return ""
        p = Path(raw_path).resolve()
        if not p.exists():
            return ""
        try:
            p.relative_to(output_root)
            return f"/api/files?path={p.relative_to(ROOT_DIR).as_posix()}"
        except ValueError:
            return ""

    items: list[dict[str, Any]] = []
    for r in records:
        row = r.model_dump()
        row["resume_file_url"] = _to_file_url(r.pdf_path)
        row["outreach_file_url"] = _to_file_url(r.outreach_path)
        items.append(row)
    return {"applications": items}


@app.post("/api/applications/status")
def update_application_status(payload: StatusUpdateRequest) -> dict[str, Any]:
    svc = _build_services()
    tracker: ApplicationTracker = svc["tracker"]
    existing = [
        r for r in tracker.list_records() if r.normalized_url == payload.normalized_url
    ]
    if not existing:
        raise HTTPException(status_code=404, detail="Application record not found.")
    rec = existing[0]
    rec.status = payload.status
    if payload.notes is not None:
        rec.notes = payload.notes
    tracker.upsert_record(rec)
    _bump_state_rev()
    return {"updated": rec.model_dump()}


@app.post("/api/scan")
def run_scan(use_llm: bool = False) -> dict[str, Any]:
    svc = _build_services()
    discovery: JobDiscoveryService = svc["discovery"]
    relevance: RelevanceFilter = svc["relevance"]
    tracker: ApplicationTracker = svc["tracker"]
    canonical: CanonicalResume = svc["canonical"]

    jobs = discovery.scan_all()
    accepted = 0
    filtered = 0
    duplicates = 0
    processed: list[dict[str, Any]] = []

    for job in jobs:
        if not job.url:
            continue
        if tracker.is_duplicate(job):
            duplicates += 1
            continue
        rel = relevance.evaluate(job=job, canonical=canonical, use_llm=use_llm)
        status = ApplicationStatus.DISCOVERED if rel.accepted else ApplicationStatus.FILTERED_OUT
        note = rel.llm_reasoning if rel.passed_rules else "; ".join(rel.rule_reasons)
        rec = ApplicationRecord(
            url=job.url,
            normalized_url=job.normalized_url,
            requisition_id=job.requisition_id,
            company_role_hash=job.company_role_hash,
            company=job.company,
            title=job.title,
            portal=job.portal.value,
            location=job.location,
            status=status,
            llm_fit_score=rel.llm_score,
            notes=note,
        )
        tracker.upsert_record(rec)
        if rel.accepted:
            accepted += 1
        else:
            filtered += 1
        processed.append(rec.model_dump())

    return {
        "discovered": len(jobs),
        "accepted": accepted,
        "filtered_out": filtered,
        "duplicates_skipped": duplicates,
        "items": processed,
    }


def _process_single_job_tailor(
    svc: dict[str, Any],
    *,
    job: JobPosting,
    use_llm: bool = True,
    email_angle: str = "hiring_manager",
    recipient_name: str = "",
) -> dict[str, Any]:
    """Shared tailoring, fact-verification, outreach drafting, PDF export, and tracker pipeline."""
    canonical: CanonicalResume = svc["canonical"]
    ats_scorer: ATSScorer = svc["ats_scorer"]
    tailor_engine: ResumeTailor = svc["tailor_engine"]
    pdf_gen: PDFGenerator = svc["pdf_gen"]
    outreach_gen: OutreachGenerator = svc["outreach_gen"]
    tracker: ApplicationTracker = svc["tracker"]

    if use_llm:
        tailored, ats_report, fact_check = tailor_engine.tailor_resume(
            job=job, canonical=canonical
        )
    else:
        baseline_report = ats_scorer.evaluate(
            jd_text=job.description, canonical=canonical, tailored=None, use_llm_extraction=False
        )
        tailored = ResumeTailor.build_deterministic_tailored(
            canonical, baseline_report.required_skills
        )
        fact_check = FactVerifier(canonical).verify(tailored)
        ats_report = ats_scorer.evaluate(
            jd_text=job.description, canonical=canonical, tailored=tailored, use_llm_extraction=False
        )

    outreach = outreach_gen.generate(
        job=job,
        canonical=canonical,
        ats_report=ats_report,
        angle=email_angle,
        recipient_name=recipient_name,
        save_to_disk=True,
        use_llm=use_llm,
    )

    target_pdf = pdf_gen.build_output_path(company=job.company, role=job.title)
    html_path = target_pdf.with_suffix(".html")
    rendered_artifact: Path
    pdf_ok = True
    try:
        rendered_artifact = pdf_gen.generate_pdf(
            canonical=canonical,
            tailored=tailored,
            company=job.company,
            role=job.title,
            output_path=target_pdf,
        )
    except Exception as exc:
        logger.warning("PDF rendering unavailable (%s); using HTML resume output.", exc)
        pdf_ok = False
        rendered_artifact = html_path

    tracker.upsert_record(
        ApplicationRecord(
            url=job.url,
            normalized_url=job.normalized_url,
            requisition_id=job.requisition_id,
            company_role_hash=job.company_role_hash,
            company=job.company,
            title=job.title,
            portal=job.portal.value,
            location=job.location,
            status=ApplicationStatus.TAILORED,
            baseline_ats_score=ats_report.baseline_score,
            tailored_ats_score=ats_report.tailored_score,
            pdf_path=str(rendered_artifact),
            outreach_path=outreach.file_path or "",
            notes=(
                f"FactCheck={'PASS' if fact_check.passed else 'VIOLATIONS'}; "
                f"ATS {ats_report.baseline_score}% -> {ats_report.tailored_score}%"
            ),
        )
    )

    rel_html = html_path.relative_to(ROOT_DIR).as_posix()
    rel_pdf = rendered_artifact.relative_to(ROOT_DIR).as_posix() if pdf_ok else ""
    found_emails = extract_recruiter_emails(job.description)
    found_profiles = extract_linkedin_profile_urls(job.description)
    return {
        "job": job.model_dump(),
        "ats_report": ats_report.model_dump(),
        "fact_check": fact_check.model_dump(),
        "tailored_resume": tailored.model_dump(),
        "outreach": outreach.model_dump(),
        "detected_recruiter_emails": found_emails,
        "detected_recruiter_email": found_emails[0] if found_emails else "",
        "detected_linkedin_profiles": found_profiles,
        "detected_linkedin_profile": found_profiles[0] if found_profiles else "",
        "html_url": f"/api/files?path={rel_html}",
        "pdf_url": f"/api/files?path={rel_pdf}" if pdf_ok else None,
        "pdf_rel_path": rel_pdf,
        "pdf_generated": pdf_ok,
    }


@app.post("/api/tailor")
def tailor_single_job(payload: TailorJobRequest) -> dict[str, Any]:
    svc = _build_services()
    discovery: JobDiscoveryService = svc["discovery"]

    job: JobPosting | None = None
    if payload.url.strip() and not payload.description.strip():
        job = discovery.fetch_job_from_url(
            payload.url.strip(),
            fallback_title=payload.title.strip() or None,
            fallback_company=payload.company.strip() or None,
        )
        if job is None:
            raise HTTPException(
                status_code=400,
                detail="Could not fetch job description from URL. Paste the Job Description text directly.",
            )
    else:
        if not payload.description.strip():
            raise HTTPException(status_code=400, detail="Provide either a Job URL or Job Description.")
        company = payload.company.strip() or "Target Company"
        title = payload.title.strip() or "Target Role"
        url = payload.url.strip() or (
            f"manual://{company.lower().replace(' ', '-')}/{title.lower().replace(' ', '-')}"
        )
        job = JobPosting(
            url=url,
            title=title,
            company=company,
            location=payload.location.strip() or "Remote",
            description=payload.description.strip(),
            portal=detect_portal(url) if url.startswith("http") else PortalType.GENERIC,
        )

    return _process_single_job_tailor(
        svc,
        job=job,
        use_llm=payload.use_llm,
        email_angle=payload.email_angle,
        recipient_name=payload.recipient_name,
    )


@app.get("/api/files")
def serve_output_file(path: str) -> FileResponse:
    """Safely serve generated resumes/outreach/screenshots inside output/."""
    target = (ROOT_DIR / path).resolve()
    output_root = (ROOT_DIR / "output").resolve()
    try:
        target.relative_to(output_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Invalid path outside output/.") from exc
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found inside output/.")
    return FileResponse(path=str(target))


@app.get("/api/config/{name}")
def get_config_file(name: str) -> dict[str, str]:
    mapping = {
        "canonical_resume": resolve_path("profile/canonical_resume.yaml"),
        "filters": resolve_path("config/filters.yaml"),
        "settings": resolve_path("config/settings.yaml"),
    }
    target = mapping.get(name)
    if target is None or not target.exists():
        raise HTTPException(status_code=404, detail="Config file not found.")
    return {"name": name, "path": str(target), "content": target.read_text(encoding="utf-8")}


@app.post("/api/config/{name}")
def save_config_file(name: str, payload: ConfigSaveRequest) -> dict[str, str]:
    mapping = {
        "canonical_resume": resolve_path("profile/canonical_resume.yaml"),
        "filters": resolve_path("config/filters.yaml"),
        "settings": resolve_path("config/settings.yaml"),
    }
    target = mapping.get(name)
    if target is None:
        raise HTTPException(status_code=404, detail="Unknown config key.")
    try:
        parsed = yaml.safe_load(payload.content)
        if not isinstance(parsed, dict):
            raise ValueError("Root YAML must be a mapping.")
        if name == "canonical_resume":
            CanonicalResume(**parsed)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid YAML / schema: {exc}") from exc

    target.write_text(payload.content, encoding="utf-8")
    if hasattr(load_app_config, "cache_clear"):
        load_app_config.cache_clear()
    return {"status": "saved", "name": name}


def _read_raw_url_queue() -> tuple[Path, list[Any]]:
    cfg = load_app_config()
    q_path = resolve_path(cfg.paths.url_queue)
    if not q_path.exists():
        return q_path, []
    try:
        data = json.loads(q_path.read_text(encoding="utf-8"))
        entries = data if isinstance(data, list) else data.get("jobs", [])
        return q_path, list(entries)
    except Exception:
        return q_path, []


def _format_queue_items(entries: list[Any]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if isinstance(entry, str):
            formatted.append(
                {
                    "index": idx,
                    "url": entry,
                    "company": "",
                    "title": "",
                    "location": "Remote",
                    "description": "",
                    "portal": detect_portal(entry).value if entry.startswith("http") else PortalType.GENERIC.value,
                    "keep": True,
                    "status": "QUEUED",
                }
            )
        elif isinstance(entry, dict) and entry.get("url"):
            url_str = str(entry["url"])
            formatted.append(
                {
                    "index": idx,
                    "url": url_str,
                    "company": str(entry.get("company", "")),
                    "title": str(entry.get("title", "")),
                    "location": str(entry.get("location", "Remote")),
                    "description": str(entry.get("description", "")),
                    "recruiter_email": str(entry.get("recruiter_email", "")),
                    "linkedin_profile_url": str(entry.get("linkedin_profile_url", "")),
                    "portal": detect_portal(url_str).value if url_str.startswith("http") else PortalType.GENERIC.value,
                    "keep": bool(entry.get("keep", True)),
                    "status": str(entry.get("status", "QUEUED")),
                    "tailored_ats_score": entry.get("tailored_ats_score"),
                }
            )
    return formatted


@app.get("/api/url-queue")
def get_url_queue() -> dict[str, Any]:
    _, entries = _read_raw_url_queue()
    return {"urls": entries, "items": _format_queue_items(entries)}


@app.post("/api/url-queue")
def add_to_url_queue(payload: UrlQueueAddRequest) -> dict[str, Any]:
    q_path, existing = _read_raw_url_queue()
    q_path.parent.mkdir(parents=True, exist_ok=True)
    seen_urls = {
        (e.strip() if isinstance(e, str) else str(e.get("url", "")).strip())
        for e in existing
        if isinstance(e, (str, dict))
    }

    for u in payload.urls:
        clean = u.strip()
        if clean and clean not in seen_urls:
            existing.append(clean)
            seen_urls.add(clean)

    for item in payload.items:
        clean_url = item.url.strip()
        if not clean_url:
            continue
        if clean_url not in seen_urls:
            existing.append(
                {
                    "url": clean_url,
                    "company": item.company.strip(),
                    "title": item.title.strip(),
                    "location": item.location.strip() or "Remote",
                    "description": item.description.strip(),
                    "recruiter_email": item.recruiter_email.strip(),
                    "linkedin_profile_url": item.linkedin_profile_url.strip(),
                    "keep": bool(item.keep),
                    "status": "QUEUED",
                }
            )
            seen_urls.add(clean_url)

    q_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    _bump_state_rev()
    return {"count": len(existing), "urls": existing, "items": _format_queue_items(existing)}


@app.post("/api/url-queue/toggle")
def toggle_url_queue_item(payload: UrlQueueToggleRequest) -> dict[str, Any]:
    """Toggle KEEP / SKIP or permanently remove an entry from data/url_queue.json."""
    target_url = payload.url.strip()
    if not target_url:
        raise HTTPException(status_code=400, detail="Job URL is required.")
    q_path, existing = _read_raw_url_queue()
    updated: list[Any] = []
    matched = False

    for entry in existing:
        entry_url = entry.strip() if isinstance(entry, str) else str(entry.get("url", "")).strip()
        if entry_url == target_url:
            matched = True
            if payload.remove:
                continue
            obj = (
                {"url": entry_url, "company": "", "title": "", "location": "Remote", "description": "", "status": "QUEUED"}
                if isinstance(entry, str)
                else dict(entry)
            )
            current_keep = bool(obj.get("keep", True))
            obj["keep"] = (not current_keep) if payload.keep is None else bool(payload.keep)
            updated.append(obj)
        else:
            updated.append(entry)

    if not matched:
        raise HTTPException(status_code=404, detail="Job URL not found in queue.")

    q_path.parent.mkdir(parents=True, exist_ok=True)
    q_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    _bump_state_rev()
    return {"count": len(updated), "urls": updated, "items": _format_queue_items(updated)}


def _execute_selected_channels_for_job(
    *,
    svc: dict[str, Any],
    entry: dict[str, Any],
    outcome: dict[str, Any],
    use_cold_email: bool,
    cold_email_auto_send: bool,
    use_portal_fill: bool,
    use_linkedin_connect: bool,
    use_linkedin_message: bool,
) -> dict[str, Any]:
    """Execute or prepare user-selected apply channels (cold email / portal / connect / message)."""
    cfg = svc["cfg"]
    vault: CredentialsVault = svc["vault"]
    canonical: CanonicalResume = svc["canonical"]
    job_dict = outcome["job"]
    outreach = outcome["outreach"]

    target_email = str(entry.get("recruiter_email") or outcome.get("detected_recruiter_email") or "").strip()
    target_profile = str(entry.get("linkedin_profile_url") or outcome.get("detected_linkedin_profile") or "").strip()
    actions: dict[str, Any] = {}

    if use_cold_email:
        if not target_email:
            actions["cold_email"] = {
                "status": "skipped_no_recruiter_email",
                "message": "No recruiter email address found in JD.",
            }
        elif cold_email_auto_send:
            pdf_rel = outcome.get("pdf_rel_path") or ""
            attach_path = (ROOT_DIR / pdf_rel).resolve() if pdf_rel and (ROOT_DIR / pdf_rel).exists() else None
            sender = GmailSender(vault=vault, config=cfg)
            try:
                sent = sender.send_email(
                    to_email=target_email,
                    subject=outreach["cold_email_subject"],
                    body=outreach["cold_email_body"],
                    attachment_path=attach_path,
                    from_name=str(canonical.personal.get("full_name", "")),
                )
                actions["cold_email"] = {
                    "status": "sent",
                    "to": target_email,
                    "message": f"Sent cold email to {target_email} via Gmail.",
                }
            except Exception as exc:
                actions["cold_email"] = {
                    "status": "blocked_or_deferred",
                    "to": target_email,
                    "message": str(exc),
                }
        else:
            actions["cold_email"] = {
                "status": "ready_for_send",
                "to": target_email,
                "message": f"Recruiter email found ({target_email}); tailored draft ready to send.",
            }

    if use_portal_fill:
        actions["portal_fill"] = {
            "status": "queued_for_portal_fill",
            "message": f"Portal form fill selected ({cfg.automation.execution_mode}).",
        }

    if use_linkedin_connect:
        if not target_profile:
            actions["linkedin_connect"] = {
                "status": "awaiting_profile_url",
                "message": "Connection note ready; provide recruiter /in/... URL to connect.",
            }
        else:
            agent = LinkedInOutreachAgent(config=cfg)
            try:
                res = agent.send_connection(
                    profile_url=target_profile,
                    note=outreach["linkedin_connection_note"],
                    target_name="",
                    company=str(job_dict.get("company", "")),
                    send_immediately=not cfg.linkedin_safety.review_before_send,
                    warm_feed=True,
                )
                actions["linkedin_connect"] = res
            except Exception as exc:
                actions["linkedin_connect"] = {
                    "status": "blocked_or_paused",
                    "profile_url": target_profile,
                    "message": str(exc),
                }

    if use_linkedin_message:
        if not target_profile:
            actions["linkedin_message"] = {
                "status": "awaiting_profile_url",
                "message": "Direct message text ready; provide connected /in/... URL to message.",
            }
        else:
            agent = LinkedInOutreachAgent(config=cfg)
            try:
                res = agent.send_message(
                    profile_url=target_profile,
                    message=outreach["cold_email_body"],
                    target_name="",
                    company=str(job_dict.get("company", "")),
                    send_immediately=not cfg.linkedin_safety.review_before_send,
                    warm_feed=False,
                )
                actions["linkedin_message"] = res
            except Exception as exc:
                actions["linkedin_message"] = {
                    "status": "blocked_or_paused",
                    "profile_url": target_profile,
                    "message": str(exc),
                }

    return actions


@app.post("/api/url-queue/start-apply")
def start_apply_for_queued_jobs(payload: UrlQueueStartApplyRequest) -> dict[str, Any]:
    """Tailor resumes & run selected channels (cold email / portal fill / LinkedIn connect / message) for KEPT queue jobs."""
    svc = _build_services()
    cfg = svc["cfg"]
    discovery: JobDiscoveryService = svc["discovery"]
    q_path, existing = _read_raw_url_queue()

    strat = cfg.apply_strategy
    use_cold_email = strat.cold_email if payload.cold_email is None else payload.cold_email
    cold_email_auto_send = (
        strat.cold_email_auto_send if payload.cold_email_auto_send is None else payload.cold_email_auto_send
    )
    use_portal_fill = (
        (strat.portal_fill or payload.launch_browser_apply)
        if payload.portal_fill is None
        else (payload.portal_fill or payload.launch_browser_apply)
    )
    use_linkedin_connect = (
        strat.linkedin_connect if payload.linkedin_connect is None else payload.linkedin_connect
    )
    use_linkedin_message = (
        strat.linkedin_message if payload.linkedin_message is None else payload.linkedin_message
    )

    kept_indices: list[tuple[int, dict[str, Any]]] = []
    for idx, raw in enumerate(existing):
        if isinstance(raw, str):
            norm = {"url": raw.strip(), "company": "", "title": "", "location": "Remote", "description": "", "keep": True}
            existing[idx] = norm
            kept_indices.append((idx, norm))
        elif isinstance(raw, dict) and raw.get("url") and bool(raw.get("keep", True)):
            kept_indices.append((idx, raw))

    if not kept_indices:
        raise HTTPException(
            status_code=400,
            detail="No queued jobs marked Keep. Toggle Keep on at least one job before Start Apply.",
        )

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for idx, entry in kept_indices:
        url_str = str(entry.get("url", "")).strip()
        company = str(entry.get("company", "")).strip()
        title = str(entry.get("title", "")).strip()
        location = str(entry.get("location", "Remote")).strip() or "Remote"
        desc = str(entry.get("description", "")).strip()

        job: JobPosting | None = None
        if desc:
            job = JobPosting(
                url=url_str,
                title=title or "Target Role",
                company=company or "Target Company",
                location=location,
                description=desc,
                portal=detect_portal(url_str) if url_str.startswith("http") else PortalType.GENERIC,
            )
        else:
            job = discovery.fetch_job_from_url(
                url_str,
                fallback_title=title or None,
                fallback_company=company or None,
            )
            if job is None:
                # Graceful offline fallback if only company/title/URL were provided without network
                if company or title:
                    job = JobPosting(
                        url=url_str,
                        title=title or "Target Role",
                        company=company or "Target Company",
                        location=location,
                        description=f"{title or 'Engineer'} at {company or 'Target Company'} ({url_str})",
                        portal=detect_portal(url_str) if url_str.startswith("http") else PortalType.GENERIC,
                    )
                else:
                    errors.append({"url": url_str, "error": "Could not fetch job description from URL."})
                    continue

        outcome = _process_single_job_tailor(
            svc,
            job=job,
            use_llm=payload.use_llm,
            email_angle=payload.email_angle,
            recipient_name=payload.recipient_name,
        )
        outcome["channel_actions"] = _execute_selected_channels_for_job(
            svc=svc,
            entry=entry,
            outcome=outcome,
            use_cold_email=use_cold_email,
            cold_email_auto_send=cold_email_auto_send,
            use_portal_fill=use_portal_fill,
            use_linkedin_connect=use_linkedin_connect,
            use_linkedin_message=use_linkedin_message,
        )
        entry["company"] = job.company
        entry["title"] = job.title
        if not entry.get("recruiter_email") and outcome.get("detected_recruiter_email"):
            entry["recruiter_email"] = outcome["detected_recruiter_email"]
        if not entry.get("linkedin_profile_url") and outcome.get("detected_linkedin_profile"):
            entry["linkedin_profile_url"] = outcome["detected_linkedin_profile"]
        entry["status"] = "TAILORED"
        entry["tailored_ats_score"] = outcome["ats_report"]["tailored_score"]
        existing[idx] = entry
        results.append(outcome)

    q_path.parent.mkdir(parents=True, exist_ok=True)
    q_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    _bump_state_rev()

    browser_apply_msg = ""
    if use_portal_fill and results:
        try:
            import playwright  # noqa: F401
            auto_submit = cfg.automation.execution_mode.lower() == "auto-submit"
            cmd = [
                sys.executable,
                str(ROOT_DIR / "main.py"),
                "--mode",
                "apply",
                "--auto-submit" if auto_submit else "--review",
            ]
            subprocess.Popen(cmd, cwd=str(ROOT_DIR), stdin=subprocess.DEVNULL)
            browser_apply_msg = f"Launched portal auto-fill ({cfg.automation.execution_mode}) for tailored jobs."
        except ImportError:
            browser_apply_msg = "Tailoring finished; Playwright not installed for Chrome auto-fill."

    return {
        "processed_count": len(results),
        "error_count": len(errors),
        "strategy": {
            "cold_email": use_cold_email,
            "cold_email_auto_send": cold_email_auto_send,
            "portal_fill": use_portal_fill,
            "linkedin_connect": use_linkedin_connect,
            "linkedin_message": use_linkedin_message,
        },
        "results": results,
        "errors": errors,
        "items": _format_queue_items(existing),
        "browser_apply_message": browser_apply_msg,
    }


@app.post("/api/actions/bootstrap-chrome")
def trigger_bootstrap_chrome() -> dict[str, str]:
    try:
        import playwright  # noqa: F401
    except ImportError as exc:
        raise HTTPException(
            status_code=400,
            detail="Playwright is not installed in this Python environment. Run: pip install -r requirements.txt && playwright install chromium",
        ) from exc
    subprocess.Popen(
        [sys.executable, str(ROOT_DIR / "main.py"), "--mode", "bootstrap-chrome"],
        stdin=subprocess.DEVNULL,
    )
    return {"status": "launched", "message": "Persistent Chrome profile window launched."}


@app.get("/api/accounts/status")
def get_accounts_status() -> dict[str, Any]:
    return CredentialsVault().status()


@app.post("/api/accounts/gmail")
def save_gmail_account(payload: GmailVaultRequest) -> dict[str, Any]:
    vault = CredentialsVault()
    try:
        vault.save_gmail_app_password(payload.gmail_address, payload.app_password)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return vault.status()


@app.delete("/api/accounts/gmail")
def delete_gmail_account() -> dict[str, Any]:
    vault = CredentialsVault()
    vault.delete_gmail_app_password()
    return vault.status()


@app.post("/api/accounts/gemini")
def save_gemini_vault(payload: GeminiVaultRequest) -> dict[str, Any]:
    vault = CredentialsVault()
    try:
        vault.save_gemini_api_key(payload.api_key)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if hasattr(load_app_config, "cache_clear"):
        load_app_config.cache_clear()
    return vault.status()


@app.delete("/api/accounts/gemini")
def delete_gemini_vault() -> dict[str, Any]:
    vault = CredentialsVault()
    vault.delete_gemini_api_key()
    if hasattr(load_app_config, "cache_clear"):
        load_app_config.cache_clear()
    return vault.status()


@app.post("/api/outreach/craft")
def craft_human_email(payload: CraftEmailRequest) -> dict[str, Any]:
    """Redraft a humanized cold email & LinkedIn note for a specific outreach angle."""
    svc = _build_services()
    canonical: CanonicalResume = svc["canonical"]
    ats_scorer: ATSScorer = svc["ats_scorer"]
    outreach_gen: OutreachGenerator = svc["outreach_gen"]

    company = payload.company.strip() or "Target Company"
    title = payload.title.strip() or "Target Role"
    desc = payload.description.strip() or f"{title} at {company}"
    job = JobPosting(
        url=f"manual://{company.lower().replace(' ', '-')}/{title.lower().replace(' ', '-')}",
        title=title,
        company=company,
        location=payload.location.strip() or "Remote",
        description=desc,
        portal=PortalType.GENERIC,
    )
    ats_report = ats_scorer.evaluate(
        jd_text=job.description, canonical=canonical, tailored=None, use_llm_extraction=False
    )
    draft = outreach_gen.generate(
        job=job,
        canonical=canonical,
        ats_report=ats_report,
        angle=payload.email_angle,
        recipient_name=payload.recipient_name,
        save_to_disk=True,
        use_llm=payload.use_llm,
    )
    return {"outreach": draft.model_dump()}


@app.get("/api/outreach/quota")
def get_email_quota() -> dict[str, Any]:
    svc = _build_services()
    return EmailSendLedger(svc["cfg"]).quota_status()


@app.post("/api/outreach/check-deliverability")
def check_email_deliverability(payload: DeliverabilityCheckRequest) -> dict[str, Any]:
    svc = _build_services()
    cfg = svc["cfg"]
    attach_file: Path | None = None
    if payload.attachment_path:
        candidate = (ROOT_DIR / payload.attachment_path).resolve()
        if candidate.exists() and candidate.is_file():
            attach_file = candidate

    guard = DeliverabilityGuard(config=cfg, ledger=EmailSendLedger(cfg))
    report = guard.inspect(
        to_email=payload.to_email or "recruiter@example.com",
        subject=payload.subject,
        body=payload.body,
        attachment_path=attach_file,
        allow_followup=payload.allow_followup,
        check_mx=bool(payload.to_email.strip()),
        enforce_rate_limits=True,
    )
    return report.model_dump()


@app.post("/api/outreach/send")
def send_cold_email(payload: SendEmailRequest) -> dict[str, Any]:
    """Explicit user-triggered Gmail SMTP send with anti-spam & rate-limit guards."""
    svc = _build_services()
    cfg = svc["cfg"]
    vault: CredentialsVault = svc["vault"]
    canonical: CanonicalResume = svc["canonical"]

    attach_file: Path | None = None
    if payload.attachment_path:
        candidate = (ROOT_DIR / payload.attachment_path).resolve()
        output_root = (ROOT_DIR / "output").resolve()
        try:
            candidate.relative_to(output_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Attachment must reside inside output/.") from exc
        if candidate.exists() and candidate.is_file():
            attach_file = candidate

    sender = GmailSender(vault=vault, config=cfg)
    try:
        return sender.send_email(
            to_email=payload.to_email,
            subject=payload.subject,
            body=payload.body,
            attachment_path=attach_file,
            from_name=str(canonical.personal.get("full_name", "")),
            allow_followup=payload.allow_followup,
        )
    except RateLimitExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (SpamGuardBlockedError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gmail SMTP send failed: {exc}") from exc


@app.get("/api/linkedin/quota")
def get_linkedin_quota() -> dict[str, Any]:
    svc = _build_services()
    return LinkedInActionLedger(svc["cfg"]).quota_status()


@app.post("/api/linkedin/check-safety")
def check_linkedin_safety(payload: LinkedInCheckRequest) -> dict[str, Any]:
    """Audit LinkedIn connection note, profile URL dedup, and velocity limits without launching Chrome."""
    svc = _build_services()
    cfg = svc["cfg"]
    guard = LinkedInSafetyGuard(config=cfg, ledger=LinkedInActionLedger(cfg))
    report = guard.inspect(
        profile_url=payload.profile_url,
        note=payload.note,
        enforce_rate_limits=True,
        allow_outside_hours=payload.allow_outside_hours,
    )
    return report.model_dump()


@app.post("/api/linkedin/send-connection")
def send_linkedin_connection(payload: LinkedInConnectRequest) -> dict[str, Any]:
    """Run anti-bot guarded LinkedIn Connect + human-typed note flow in persistent Chrome."""
    svc = _build_services()
    cfg = svc["cfg"]
    agent = LinkedInOutreachAgent(config=cfg)
    try:
        return agent.send_connection(
            profile_url=payload.profile_url,
            note=payload.note,
            target_name=payload.target_name,
            company=payload.company,
            send_immediately=payload.send_immediately,
            allow_outside_hours=payload.allow_outside_hours,
            warm_feed=payload.warm_feed,
        )
    except LinkedInRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except LinkedInSafetyBlockedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LinkedInCheckpointError as exc:
        raise HTTPException(status_code=423, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LinkedIn browser flow failed: {exc}") from exc


@app.post("/api/linkedin/send-message")
def send_linkedin_direct_message(payload: LinkedInMessageRequest) -> dict[str, Any]:
    """Run anti-bot guarded LinkedIn Direct Message flow on an already-connected profile."""
    svc = _build_services()
    cfg = svc["cfg"]
    agent = LinkedInOutreachAgent(config=cfg)
    try:
        return agent.send_message(
            profile_url=payload.profile_url,
            message=payload.message,
            target_name=payload.target_name,
            company=payload.company,
            send_immediately=payload.send_immediately,
            allow_outside_hours=payload.allow_outside_hours,
            warm_feed=payload.warm_feed,
        )
    except LinkedInRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except LinkedInSafetyBlockedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LinkedInCheckpointError as exc:
        raise HTTPException(status_code=423, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LinkedIn DM flow failed: {exc}") from exc


ALL_DISCOVERY_SOURCES: tuple[str, ...] = (
    "greenhouse",
    "lever",
    "ashby",
    "workable",
    "smartrecruiters",
    "bamboohr",
    "workday",
    "remoteok",
    "remotive",
    "weworkremotely",
    "linkedin",
    "indeed",
    "url_queue",
)


def _serialize_controls(cfg: Any) -> dict[str, Any]:
    return {
        "strata_routing_mode": cfg.llm.strata_routing_mode,
        "strict_fact_verification": cfg.scoring.strict_fact_verification,
        "execution_mode": cfg.automation.execution_mode,
        "use_stealth": cfg.automation.use_stealth,
        "screenshot_before_submit": cfg.automation.screenshot_before_submit,
        "max_daily_applications": cfg.automation.max_daily_applications,
        "auto_submit_min_ats_score": cfg.automation.auto_submit_min_ats_score,
        "linkedin_enforce_active_hours": cfg.linkedin_safety.enforce_active_hours,
        "linkedin_review_before_send": cfg.linkedin_safety.review_before_send,
        "linkedin_block_identical_note_reuse": cfg.linkedin_safety.block_identical_note_reuse,
        "linkedin_max_daily_connections": cfg.linkedin_safety.max_daily_connections,
        "linkedin_max_weekly_connections": cfg.linkedin_safety.max_weekly_connections,
        "linkedin_max_hourly_connections": cfg.linkedin_safety.max_hourly_connections,
        "linkedin_min_cooldown_seconds": cfg.linkedin_safety.min_cooldown_seconds,
        "email_block_identical_body_reuse": cfg.outreach_email.block_identical_body_reuse,
        "email_verify_recipient_domain": cfg.outreach_email.verify_recipient_domain,
        "email_max_daily": cfg.outreach_email.max_daily_emails,
        "email_max_hourly": cfg.outreach_email.max_hourly_emails,
        "email_min_cooldown_seconds": cfg.outreach_email.min_cooldown_seconds,
        "enable_google_sheets": cfg.tracking.enable_google_sheets,
        "always_write_csv_backup": cfg.tracking.always_write_csv_backup,
        "enabled_sources": list(cfg.discovery.enabled_sources),
        "available_sources": list(ALL_DISCOVERY_SOURCES),
        "apply_cold_email": cfg.apply_strategy.cold_email,
        "apply_cold_email_auto_send": cfg.apply_strategy.cold_email_auto_send,
        "apply_portal_fill": cfg.apply_strategy.portal_fill,
        "apply_linkedin_connect": cfg.apply_strategy.linkedin_connect,
        "apply_linkedin_message": cfg.apply_strategy.linkedin_message,
    }


@app.get("/api/controls")
def get_controls() -> dict[str, Any]:
    """Return all live ApplyForge toggle switches and numeric safety controls."""
    svc = _build_services()
    return _serialize_controls(svc["cfg"])


@app.post("/api/controls")
def update_controls(payload: ControlsUpdateRequest) -> dict[str, Any]:
    """Apply live toggle/threshold changes to in-memory config and config/settings.yaml."""
    svc = _build_services()
    cfg = svc["cfg"]

    valid_routing = {"hybrid", "local_only", "cloud_only", "auto_escalate"}
    if payload.strata_routing_mode is not None:
        if payload.strata_routing_mode not in valid_routing:
            raise HTTPException(status_code=400, detail=f"Invalid routing mode: {payload.strata_routing_mode}")
        cfg.llm.strata_routing_mode = payload.strata_routing_mode
    if payload.strict_fact_verification is not None:
        cfg.scoring.strict_fact_verification = payload.strict_fact_verification
    if payload.execution_mode is not None:
        if payload.execution_mode not in {"review-each", "auto-submit"}:
            raise HTTPException(status_code=400, detail="execution_mode must be review-each or auto-submit")
        cfg.automation.execution_mode = payload.execution_mode
    if payload.use_stealth is not None:
        cfg.automation.use_stealth = payload.use_stealth
    if payload.screenshot_before_submit is not None:
        cfg.automation.screenshot_before_submit = payload.screenshot_before_submit
    if payload.max_daily_applications is not None:
        cfg.automation.max_daily_applications = max(1, payload.max_daily_applications)
    if payload.auto_submit_min_ats_score is not None:
        cfg.automation.auto_submit_min_ats_score = max(0.0, min(100.0, payload.auto_submit_min_ats_score))

    if payload.linkedin_enforce_active_hours is not None:
        cfg.linkedin_safety.enforce_active_hours = payload.linkedin_enforce_active_hours
    if payload.linkedin_review_before_send is not None:
        cfg.linkedin_safety.review_before_send = payload.linkedin_review_before_send
    if payload.linkedin_block_identical_note_reuse is not None:
        cfg.linkedin_safety.block_identical_note_reuse = payload.linkedin_block_identical_note_reuse
    if payload.linkedin_max_daily_connections is not None:
        cfg.linkedin_safety.max_daily_connections = max(1, payload.linkedin_max_daily_connections)
    if payload.linkedin_max_weekly_connections is not None:
        cfg.linkedin_safety.max_weekly_connections = max(1, payload.linkedin_max_weekly_connections)
    if payload.linkedin_max_hourly_connections is not None:
        cfg.linkedin_safety.max_hourly_connections = max(1, payload.linkedin_max_hourly_connections)
    if payload.linkedin_min_cooldown_seconds is not None:
        cfg.linkedin_safety.min_cooldown_seconds = max(0, payload.linkedin_min_cooldown_seconds)

    if payload.email_block_identical_body_reuse is not None:
        cfg.outreach_email.block_identical_body_reuse = payload.email_block_identical_body_reuse
    if payload.email_verify_recipient_domain is not None:
        cfg.outreach_email.verify_recipient_domain = payload.email_verify_recipient_domain
    if payload.email_max_daily is not None:
        cfg.outreach_email.max_daily_emails = max(1, payload.email_max_daily)
    if payload.email_max_hourly is not None:
        cfg.outreach_email.max_hourly_emails = max(1, payload.email_max_hourly)
    if payload.email_min_cooldown_seconds is not None:
        cfg.outreach_email.min_cooldown_seconds = max(0, payload.email_min_cooldown_seconds)

    if payload.enable_google_sheets is not None:
        cfg.tracking.enable_google_sheets = payload.enable_google_sheets
    if payload.always_write_csv_backup is not None:
        cfg.tracking.always_write_csv_backup = payload.always_write_csv_backup
    if payload.enabled_sources is not None:
        allowed = set(ALL_DISCOVERY_SOURCES)
        cfg.discovery.enabled_sources = [s for s in payload.enabled_sources if s in allowed]
    if payload.apply_cold_email is not None:
        cfg.apply_strategy.cold_email = payload.apply_cold_email
    if payload.apply_cold_email_auto_send is not None:
        cfg.apply_strategy.cold_email_auto_send = payload.apply_cold_email_auto_send
    if payload.apply_portal_fill is not None:
        cfg.apply_strategy.portal_fill = payload.apply_portal_fill
    if payload.apply_linkedin_connect is not None:
        cfg.apply_strategy.linkedin_connect = payload.apply_linkedin_connect
    if payload.apply_linkedin_message is not None:
        cfg.apply_strategy.linkedin_message = payload.apply_linkedin_message

    # Persist into config/settings.yaml when running inside workspace (never mock paths)
    settings_path = ROOT_DIR / "config" / "settings.yaml"
    if settings_path.exists():
        raw = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            raw.setdefault("llm", {})["strata_routing_mode"] = cfg.llm.strata_routing_mode
            raw.setdefault("scoring", {})["strict_fact_verification"] = cfg.scoring.strict_fact_verification
            raw.setdefault("automation", {})["execution_mode"] = cfg.automation.execution_mode
            raw["automation"]["use_stealth"] = cfg.automation.use_stealth
            raw["automation"]["screenshot_before_submit"] = cfg.automation.screenshot_before_submit
            raw["automation"]["max_daily_applications"] = cfg.automation.max_daily_applications
            raw["automation"]["auto_submit_min_ats_score"] = cfg.automation.auto_submit_min_ats_score
            raw.setdefault("linkedin_safety", {})["enforce_active_hours"] = cfg.linkedin_safety.enforce_active_hours
            raw["linkedin_safety"]["review_before_send"] = cfg.linkedin_safety.review_before_send
            raw["linkedin_safety"]["block_identical_note_reuse"] = cfg.linkedin_safety.block_identical_note_reuse
            raw["linkedin_safety"]["max_daily_connections"] = cfg.linkedin_safety.max_daily_connections
            raw["linkedin_safety"]["max_weekly_connections"] = cfg.linkedin_safety.max_weekly_connections
            raw["linkedin_safety"]["max_hourly_connections"] = cfg.linkedin_safety.max_hourly_connections
            raw["linkedin_safety"]["min_cooldown_seconds"] = cfg.linkedin_safety.min_cooldown_seconds
            raw.setdefault("outreach_email", {})["block_identical_body_reuse"] = cfg.outreach_email.block_identical_body_reuse
            raw["outreach_email"]["verify_recipient_domain"] = cfg.outreach_email.verify_recipient_domain
            raw["outreach_email"]["max_daily_emails"] = cfg.outreach_email.max_daily_emails
            raw["outreach_email"]["max_hourly_emails"] = cfg.outreach_email.max_hourly_emails
            raw["outreach_email"]["min_cooldown_seconds"] = cfg.outreach_email.min_cooldown_seconds
            raw.setdefault("tracking", {})["enable_google_sheets"] = cfg.tracking.enable_google_sheets
            raw["tracking"]["always_write_csv_backup"] = cfg.tracking.always_write_csv_backup
            raw.setdefault("discovery", {})["enabled_sources"] = list(cfg.discovery.enabled_sources)
            raw.setdefault("apply_strategy", {})["cold_email"] = cfg.apply_strategy.cold_email
            raw["apply_strategy"]["cold_email_auto_send"] = cfg.apply_strategy.cold_email_auto_send
            raw["apply_strategy"]["portal_fill"] = cfg.apply_strategy.portal_fill
            raw["apply_strategy"]["linkedin_connect"] = cfg.apply_strategy.linkedin_connect
            raw["apply_strategy"]["linkedin_message"] = cfg.apply_strategy.linkedin_message
            settings_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    # Sync process env overrides so load_app_config reads updated modes cleanly
    import os
    os.environ["STRATA_ROUTING_MODE"] = cfg.llm.strata_routing_mode
    os.environ["EXECUTION_MODE"] = cfg.automation.execution_mode
    os.environ["MAX_DAILY_APPLICATIONS"] = str(cfg.automation.max_daily_applications)
    if hasattr(load_app_config, "cache_clear"):
        load_app_config.cache_clear()
    _bump_state_rev()

    return _serialize_controls(cfg)


@app.post("/api/actions/apply")
def trigger_portal_apply(payload: ApplyPortalRequest) -> dict[str, Any]:
    """Launch portal form auto-fill (`main.py --mode apply`) in persistent Chrome."""
    try:
        import playwright  # noqa: F401
    except ImportError as exc:
        raise HTTPException(
            status_code=400,
            detail="Playwright is not installed in this Python environment. Run: pip install -r requirements.txt && playwright install chromium",
        ) from exc

    cmd = [sys.executable, str(ROOT_DIR / "main.py"), "--mode", "apply"]
    if payload.url.strip():
        cmd.extend(["--url", payload.url.strip()])
    cmd.append("--auto-submit" if payload.auto_submit else "--review")

    subprocess.Popen(cmd, cwd=str(ROOT_DIR), stdin=subprocess.DEVNULL)
    mode_lbl = "auto-submit" if payload.auto_submit else "review-each"
    target_lbl = payload.url.strip() or "all TAILORED queue jobs"
    return {
        "status": "launched",
        "mode": mode_lbl,
        "message": f"Portal auto-fill started ({mode_lbl}) for {target_lbl}.",
    }


@app.post("/api/actions/strata/start")
def trigger_start_strata() -> dict[str, Any]:
    """Check Strata availability or start the local Strata Qwen4 server if installed."""
    svc = _build_services()
    cfg = svc["cfg"]
    llm: StrataLLMClient = svc["llm_client"]
    if llm._http_endpoint_reachable(cfg.env.local_llm_base_url):
        return {
            "status": "already_online",
            "base_url": cfg.env.local_llm_base_url,
            "message": f"Strata is already online at {cfg.env.local_llm_base_url}.",
        }
    from scripts.launch_stack import _resolve_strata_launch_cmd

    cmd = _resolve_strata_launch_cmd(cfg.env.strata_port or 8095, cfg.env.strata_profile_path)
    if not cmd:
        raise HTTPException(
            status_code=404,
            detail="Strata binary/profile not found. Install Strata or configure STRATA_PROFILE_PATH.",
        )
    subprocess.Popen(cmd, cwd=str(ROOT_DIR), stdin=subprocess.DEVNULL)
    return {
        "status": "starting",
        "base_url": cfg.env.local_llm_base_url,
        "message": f"Starting Strata Qwen4 server on port {cfg.env.strata_port or 8095} (takes ~30-60s to load weights).",
    }


class RemotePairRequest(BaseModel):
    token: str


class TailscaleServeRequest(BaseModel):
    enable: bool = True


@app.post("/api/remote/pair")
def remote_pair_login(payload: RemotePairRequest, request: Request) -> JSONResponse:
    """Verify pairing token from mobile device and issue an HttpOnly signed session cookie."""
    cfg = load_app_config()
    auth = _get_auth_manager(cfg)
    client_host = request.client.host if request.client else "unknown"
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    client_ip = forwarded or client_host

    if auth.is_locked_out(client_ip):
        raise HTTPException(status_code=429, detail="Too many invalid token attempts. Try again in 60s.")
    if not auth.verify_pairing_token(payload.token, client_ip=client_ip):
        raise HTTPException(status_code=401, detail="Invalid pairing token.")

    resp = JSONResponse({"status": "paired"})
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=auth.create_session_cookie(),
        httponly=True,
        samesite="lax",
        secure=(request.url.scheme == "https"),
        max_age=auth.session_ttl_seconds,
    )
    return resp


@app.get("/api/remote/info")
def get_remote_info(request: Request) -> dict[str, Any]:
    """Return active mobile pairing links (Tailscale / Wi-Fi LAN / HTTPS Serve) & socket count."""
    cfg = load_app_config()
    auth = _get_auth_manager(cfg)
    data = build_remote_urls(cfg, auth, running_scheme=request.url.scheme)
    data["connected_clients"] = SOCKET_HUB.client_count
    return data


@app.post("/api/remote/rotate-token")
def rotate_remote_token(request: Request) -> dict[str, Any]:
    """Rotate pairing token & cookie secret (immediately revokes existing mobile sessions)."""
    cfg = load_app_config()
    auth = _get_auth_manager(cfg)
    auth.rotate_token()
    _bump_state_rev()
    data = build_remote_urls(cfg, auth, running_scheme=request.url.scheme)
    data["connected_clients"] = SOCKET_HUB.client_count
    return data


@app.post("/api/remote/tailscale-serve")
def control_tailscale_serve(payload: TailscaleServeRequest, request: Request) -> dict[str, Any]:
    """Enable or disable Tailscale Serve HTTPS proxy to expose a trusted TLS mobile link."""
    cfg = load_app_config()
    try:
        res = toggle_tailscale_serve(
            enable=payload.enable,
            local_port=cfg.remote_access.port,
            local_tls=cfg.remote_access.use_tls,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    auth = _get_auth_manager(cfg)
    info = build_remote_urls(cfg, auth, running_scheme=request.url.scheme)
    return {**res, "remote": info}


@app.websocket("/ws/remote")
async def remote_control_websocket(websocket: WebSocket) -> None:
    """
    Authenticated Secure WebSocket (WSS over TLS) channel for real-time mobile & desktop sync.
    """
    cfg = load_app_config()
    auth = _get_auth_manager(cfg)
    client_host = websocket.client.host if websocket.client else None
    q_params = dict(websocket.query_params)
    # Allow ?token= or ?pair= for WebSocket handshakes alongside HttpOnly session cookie
    ws_query = {"pair": q_params.get("token") or q_params.get("pair") or ""}
    authorized, _ = auth.authorize_request(
        client_host=client_host,
        headers=websocket.headers,
        cookies=websocket.cookies,
        query_params=ws_query,
        require_token_on_localhost=cfg.remote_access.require_token_on_localhost,
    )
    if not authorized:
        await websocket.close(code=4401)
        return

    await websocket.accept()
    await SOCKET_HUB.connect(websocket)

    async def _send_state() -> None:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "state",
                    "rev": _STATE_REV,
                    "connected_clients": SOCKET_HUB.client_count,
                    "status": system_status(),
                }
            )
        )

    await _send_state()
    last_seen_rev = _STATE_REV
    stop_watcher = asyncio.Event()

    async def _watch_updates() -> None:
        nonlocal last_seen_rev
        while not stop_watcher.is_set():
            await asyncio.sleep(0.8)
            if _STATE_REV != last_seen_rev:
                last_seen_rev = _STATE_REV
                try:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "sync",
                                "rev": _STATE_REV,
                                "connected_clients": SOCKET_HUB.client_count,
                            }
                        )
                    )
                except Exception:
                    break

    watcher_task = asyncio.create_task(_watch_updates())
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except Exception:
                await websocket.send_text(json.dumps({"type": "error", "detail": "Invalid JSON frame"}))
                continue

            action = str(msg.get("action", "")).lower()
            if action == "ping":
                await websocket.send_text(
                    json.dumps({"type": "pong", "connected_clients": SOCKET_HUB.client_count})
                )
            elif action == "refresh":
                await _send_state()
            elif action == "toggle_control" and isinstance(msg.get("patch"), dict):
                updated = update_controls(ControlsUpdateRequest(**msg["patch"]))
                last_seen_rev = _STATE_REV
                await SOCKET_HUB.broadcast({"type": "controls_updated", "controls": updated})
            elif action == "toggle_queue" and msg.get("url"):
                res_q = toggle_url_queue_item(
                    UrlQueueToggleRequest(
                        url=str(msg["url"]),
                        keep=msg.get("keep"),
                        remove=bool(msg.get("remove", False)),
                    )
                )
                last_seen_rev = _STATE_REV
                await SOCKET_HUB.broadcast({"type": "queue_updated", "items": res_q["items"]})
    except WebSocketDisconnect:
        pass
    finally:
        stop_watcher.set()
        watcher_task.cancel()
        SOCKET_HUB.disconnect(websocket)
