"""Comprehensive tests for all ApplyForge GUI buttons, API endpoints, and edge cases."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from core.ats_scorer import ATSScorer
from core.config import load_app_config, load_canonical_resume, load_filter_rules
from core.credentials_vault import CredentialsVault
from core.job_discovery import JobDiscoveryService
from core.llm_client import OllamaLLMClient
from core.outreach_generator import OutreachGenerator
from core.pdf_generator import PDFGenerator
from core.relevance_filter import RelevanceFilter
from core.tailor import ResumeTailor
from tracking.sheets_logger import ApplicationTracker
import ui.server as ui_server


def _setup_isolated_ui(tmp_path: Path, monkeypatch):
    cfg = load_app_config().model_copy(deep=True)
    cfg.paths.database = str(tmp_path / "applied_jobs.db")
    cfg.paths.csv_fallback_path = str(tmp_path / "applications.csv")
    cfg.paths.resumes_output_dir = str(tmp_path / "output" / "resumes")
    cfg.paths.outreach_output_dir = str(tmp_path / "output" / "outreach")
    cfg.paths.url_queue = str(tmp_path / "url_queue.json")
    cfg.remote_access.auth_state_file = str(tmp_path / "remote_auth.json")
    cfg.remote_access.cert_file = str(tmp_path / "certs" / "applyforge.crt")
    cfg.remote_access.key_file = str(tmp_path / "certs" / "applyforge.key")
    cfg.tracking.enable_google_sheets = False
    cfg.discovery.enabled_sources = ["url_queue"]
    # Clear Gemini & Ollama so LLM fallback path is deterministically tested without network waits
    cfg.env.gemini_api_key = ""
    cfg.env.local_llm_base_url = "http://127.0.0.1:59999/v1"
    cfg.env.llm_base_url = "http://127.0.0.1:59999/v1"
    cfg.env.ollama_auto_start = False
    cfg.llm.timeout_seconds = 1

    def fake_build_services():
        canonical = load_canonical_resume()
        rules = load_filter_rules()
        llm_client = OllamaLLMClient(cfg)
        tracker = ApplicationTracker(cfg)
        discovery = JobDiscoveryService(cfg)
        relevance = RelevanceFilter(config=cfg, rules=rules, llm_client=llm_client)
        ats_scorer = ATSScorer(llm_client)
        tailor_engine = ResumeTailor(config=cfg, llm_client=llm_client, ats_scorer=ats_scorer)
        pdf_gen = PDFGenerator(cfg)
        outreach_gen = OutreachGenerator(config=cfg, llm_client=llm_client)
        vault = CredentialsVault(metadata_path=tmp_path / "accounts.json")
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

    monkeypatch.setattr(ui_server, "_build_services", fake_build_services)
    monkeypatch.setattr(ui_server, "load_app_config", lambda: cfg)
    monkeypatch.setattr(ui_server, "ROOT_DIR", tmp_path)
    return cfg


def test_all_ui_buttons_and_endpoints(tmp_path: Path, monkeypatch) -> None:
    cfg = _setup_isolated_ui(tmp_path, monkeypatch)
    client = TestClient(ui_server.app)

    # 1. Dashboard HTML renders all tabs & button handlers
    home = client.get("/")
    assert home.status_code == 200
    for expected in (
        "ApplyForge Control Center",
        "runTailor()",
        "runScan()",
        "addQueueUrls()",
        "loadApplications()",
        "loadConfigFile()",
        "saveConfigFile()",
        "bootstrapChrome()",
        "copyText('outreachBody', this)",
        "copyText('linkedinNote', this)",
        "pushControl(",
        "toggleSource(",
        "runPortalApply(",
        "startOllama()",
        "Function Toggles",
        "toggleQueueKeep(",
        "removeFromQueue(",
        "startApplyQueue()",
        "addTailorJobToQueue()",
        "sendLinkedInMessage()",
        "apply_cold_email",
        "apply_linkedin_message",
        "connectRemoteSocket()",
        "loadRemoteInfo()",
        "rotateRemoteToken()",
        "switchProfile(",
        "createNewProfile()",
        "loadProfiles()",
        "loadScannedJobs()",
        "scannedReviewList",
        "tailorEmailDeliveryToggle",
        "queueEmailDeliveryToggle",
        "sendTailoredCardEmail(",
        "sendAllReadyTailoredMails()",
        "openOutreachFromTracker(",
        "filterSettingsCategory(",
        "openSettingsCategory(",
        "filterSettingsSearch()",
        "setSourcePreset(",
        "cat-ai",
        "cat-discovery",
        "cat-apply",
        "cat-email",
        "cat-linkedin",
        "cat-tracking",
        "cat-yaml",
        "scanQuickFilterDrawer",
        "scanActiveFiltersSummary",
    ):
        assert expected in home.text

    # 2. System status pill endpoint
    status = client.get("/api/system/status")
    assert status.status_code == 200
    assert status.json()["candidate_name"] == "Zahid Ullah Khan"

    # 3. Tailor button (use_llm=False) + serving generated HTML file + path traversal block
    tailor_res = client.post(
        "/api/tailor",
        json={
            "company": "Acme AI",
            "title": "Machine Learning Engineer",
            "location": "Remote",
            "description": "Looking for Python, PyTorch, Computer Vision, SQL, and Power BI experience.",
            "use_llm": False,
        },
    )
    assert tailor_res.status_code == 200
    payload = tailor_res.json()
    assert payload["fact_check"]["passed"] is True
    assert payload["ats_report"]["tailored_score"] > 50.0
    assert "Python" in payload["ats_report"]["matched_keywords"]
    assert "Machine Learning Engineer" in payload["outreach"]["cold_email_subject"]

    served_html = client.get(payload["html_url"])
    assert served_html.status_code == 200
    assert "Zahid Ullah Khan" in served_html.text

    traversal = client.get("/api/files?path=../../.env.example")
    assert traversal.status_code == 404

    # 4. Tailor button with use_llm=True gracefully falls back when offline/no API key
    tailor_llm_fallback = client.post(
        "/api/tailor",
        json={
            "company": "Beta Robotics",
            "title": "Computer Vision Engineer",
            "location": "Remote",
            "description": "Require Python, PyTorch, Computer Vision, and Data Annotation.",
            "use_llm": True,
        },
    )
    assert tailor_llm_fallback.status_code == 200
    assert tailor_llm_fallback.json()["fact_check"]["passed"] is True

    # 5. URL Queue button + Scan button (using pre-hydrated queue entries)
    queue_path = Path(cfg.paths.url_queue)
    queue_path.write_text(
        json.dumps(
            [
                {
                    "url": "https://boards.greenhouse.io/acme/jobs/100",
                    "title": "Machine Learning Engineer",
                    "company": "Gamma AI",
                    "location": "Remote",
                    "description": "Python, PyTorch, SQL, Computer Vision, and Machine Learning.",
                },
                {
                    "url": "https://boards.greenhouse.io/acme/jobs/101",
                    "title": "Sales Intern",
                    "company": "Crossover",
                    "location": "On-site",
                    "description": "Unpaid internship.",
                },
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(ui_server, "resolve_path", lambda p: (tmp_path / p).resolve() if not Path(p).is_absolute() else Path(p))
    q_add = client.post("/api/url-queue", json={"urls": ["https://jobs.lever.co/example/abc"]})
    assert q_add.status_code == 200
    q_get = client.get("/api/url-queue")
    assert q_get.status_code == 200
    assert len(q_get.json()["urls"]) == 3

    # Clear last raw URL without description so scan stays offline-deterministic
    queue_path.write_text(json.dumps(q_get.json()["urls"][:2]), encoding="utf-8")
    scan_res = client.post("/api/scan?use_llm=false")
    assert scan_res.status_code == 200
    scan_data = scan_res.json()
    assert scan_data["discovered"] == 2
    assert scan_data["accepted"] == 1
    assert scan_data["filtered_out"] == 1

    # Second scan must deduplicate both entries
    scan_dup = client.post("/api/scan?use_llm=false")
    assert scan_dup.status_code == 200
    assert scan_dup.json()["duplicates_skipped"] == 2

    # 5b. Persistent Scanned Jobs Review List (filter, queue, skip, bulk clear)
    rev_all = client.get("/api/scanned-jobs")
    assert rev_all.status_code == 200
    assert rev_all.json()["counts"]["total"] == 2
    assert rev_all.json()["counts"]["accepted"] == 1
    assert rev_all.json()["counts"]["filtered_out"] == 1

    rev_acc = client.get("/api/scanned-jobs?status_filter=accepted")
    assert rev_acc.status_code == 200
    assert len(rev_acc.json()["items"]) == 1
    assert rev_acc.json()["items"][0]["company"] == "Gamma AI"
    assert "PyTorch" in rev_acc.json()["items"][0]["description"]

    skip_res = client.post(
        "/api/scanned-jobs/review",
        json={"url": "https://boards.greenhouse.io/acme/jobs/101", "action": "skip"},
    )
    assert skip_res.status_code == 200
    assert skip_res.json()["counts"]["skipped"] == 1

    queue_acc = client.post("/api/scanned-jobs/bulk", json={"action": "queue_all_accepted"})
    assert queue_acc.status_code == 200
    assert queue_acc.json()["counts"]["queued"] == 1

    clr_flt = client.post("/api/scanned-jobs/bulk", json={"action": "clear_filtered"})
    assert clr_flt.status_code == 200
    assert clr_flt.json()["counts"]["total"] == 1

    # 5c. Host safeguards (Lever/Amazon/Darwinbox) & LinkedIn stale >7d 'Likely Closed' badge
    from core.scanned_store import evaluate_job_advisories
    lever_adv = evaluate_job_advisories(portal="lever", url="https://jobs.lever.co/acme/1")
    assert "Manual Click" in lever_adv["safeguard_badge"]
    amz_adv = evaluate_job_advisories(portal="amazon_jobs", url="https://www.amazon.jobs/en/jobs/1")
    assert "Sign-In" in amz_adv["safeguard_badge"]
    dbx_adv = evaluate_job_advisories(portal="darwinbox", url="https://acme.darwinbox.in/ms/candidate")
    assert "Bot Protection" in dbx_adv["safeguard_badge"]
    li_stale = evaluate_job_advisories(portal="linkedin", url="https://linkedin.com/jobs/view/1", posted_at="14 days ago")
    assert li_stale["likely_closed"] is True
    assert "Likely Closed" in li_stale["stale_badge"]

    # 6. Applications Tracker list + filter + status dropdown update
    apps_all = client.get("/api/applications").json()["applications"]
    assert len(apps_all) == 4
    tailored_apps = client.get("/api/applications?status=TAILORED").json()["applications"]
    assert len(tailored_apps) == 2
    assert tailored_apps[0]["resume_file_url"].startswith("/api/files?path=")
    assert tailored_apps[0]["outreach_file_url"].startswith("/api/files?path=")

    target_norm_url = tailored_apps[0]["normalized_url"]
    upd = client.post(
        "/api/applications/status",
        json={"normalized_url": target_norm_url, "status": "SUBMITTED"},
    )
    assert upd.status_code == 200
    assert upd.json()["updated"]["status"] == "SUBMITTED"
    assert client.get("/api/system/status").json()["automation"]["submitted_today"] == 1

    # 7. Config Editor load, invalid YAML/schema rejection, and valid save
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "profile").mkdir(parents=True, exist_ok=True)
    for rel in ("profile/canonical_resume.yaml", "config/filters.yaml", "config/settings.yaml"):
        src = Path(__file__).resolve().parent.parent / rel
        (tmp_path / rel).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    cfg_get = client.get("/api/config/filters")
    assert cfg_get.status_code == 200
    assert "title_whitelist" in cfg_get.json()["content"]

    bad_yaml = client.post("/api/config/filters", json={"content": "title_whitelist: [unclosed"})
    assert bad_yaml.status_code == 400

    bad_schema = client.post("/api/config/canonical_resume", json={"content": "schema_version: '1.0'\n"})
    assert bad_schema.status_code == 400

    good_save = client.post("/api/config/filters", json={"content": cfg_get.json()["content"]})
    assert good_save.status_code == 200
    assert good_save.json()["status"] == "saved"

    # 8. Chrome profile button spawns main.py --mode bootstrap-chrome with stdin=DEVNULL
    spawned: list[list[str]] = []
    monkeypatch.setattr(ui_server.subprocess, "Popen", lambda cmd, **_kw: spawned.append(cmd))
    chrome_res = client.post("/api/actions/bootstrap-chrome")
    assert chrome_res.status_code == 200
    assert chrome_res.json()["status"] == "launched"
    assert "--mode" in spawned[0] and "bootstrap-chrome" in spawned[0]


def test_accounts_vault_and_send_cold_email_flow(tmp_path: Path, monkeypatch) -> None:
    import core.credentials_vault as vault_mod
    import core.email_sender as email_mod
    from core.credentials_vault import CredentialsVault

    # In-memory fake keyring so tests never touch real Windows Credential Manager
    store: dict[tuple[str, str], str] = {}

    class _FakeKeyringModule:
        @staticmethod
        def set_password(service: str, user: str, pwd: str) -> None:
            store[(service, user)] = pwd

        @staticmethod
        def get_password(service: str, user: str) -> str | None:
            return store.get((service, user))

        @staticmethod
        def delete_password(service: str, user: str) -> None:
            store.pop((service, user), None)

        @staticmethod
        def get_keyring():
            return _FakeKeyringModule()

    monkeypatch.setattr(CredentialsVault, "_get_keyring", staticmethod(lambda: _FakeKeyringModule()))
    monkeypatch.setattr(
        ui_server,
        "CredentialsVault",
        lambda: CredentialsVault(metadata_path=tmp_path / "accounts.json"),
    )

    cfg = _setup_isolated_ui(tmp_path, monkeypatch)
    monkeypatch.setattr(
        vault_mod,
        "resolve_path",
        lambda p: (tmp_path / p).resolve() if not Path(p).is_absolute() else Path(p),
    )

    sent_messages: list[dict] = []

    class _FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int = 20) -> None:
            self.host = host
            self.port = port

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def login(self, user: str, password: str) -> None:
            sent_messages.append({"login_user": user, "login_pwd": password})

        def send_message(self, msg) -> None:
            sent_messages.append(
                {
                    "from": msg["From"],
                    "to": msg["To"],
                    "subject": msg["Subject"],
                    "attachments": [a.get_filename() for a in msg.iter_attachments()],
                }
            )

    monkeypatch.setattr(email_mod.smtplib, "SMTP_SSL", _FakeSMTP)

    client = TestClient(ui_server.app)

    # Non-16-letter passwords (e.g. regular Google password) must be rejected cleanly
    bad_pw_res = client.post(
        "/api/accounts/gmail",
        json={"gmail_address": "fbpzahid4830@gmail.com", "app_password": "RegularPassword123!@#45"},
    )
    assert bad_pw_res.status_code == 400
    assert "16-letter Google App Password" in bad_pw_res.json()["detail"]

    # Save 16-char Gmail App Password with spaces (should strip spaces and store in keyring)
    save_res = client.post(
        "/api/accounts/gmail",
        json={"gmail_address": "fbpzahid4830@gmail.com", "app_password": "abcd efgh ijkl mnop"},
    )
    assert save_res.status_code == 200
    assert save_res.json()["gmail_configured"] is True
    assert save_res.json()["app_password_format_ok"] is True
    assert store[("ApplyForge.Gmail", "fbpzahid4830@gmail.com")] == "abcdefghijklmnop"
    # Verify /api/accounts/gmail/test verifies live SMTP connection
    test_res = client.post("/api/accounts/gmail/test")
    assert test_res.status_code == 200
    assert test_res.json()["ok"] is True
    assert test_res.json()["port"] == 465
    assert sent_messages[0]["login_pwd"] == "abcdefghijklmnop"
    sent_messages.clear()
    # Verify metadata file on disk does NOT contain the password
    meta_text = (tmp_path / "accounts.json").read_text(encoding="utf-8")
    assert "abcdefghijklmnop" not in meta_text

    # Generate a tailored resume first so we have a real PDF attachment inside tmp_path/output/
    tailor_res = client.post(
        "/api/tailor",
        json={
            "company": "Acme AI",
            "title": "ML Engineer",
            "description": "Python and PyTorch",
            "use_llm": False,
        },
    )
    assert tailor_res.status_code == 200
    pdf_rel = tailor_res.json()["pdf_rel_path"]

    craft_res = client.post(
        "/api/outreach/craft",
        json={
            "company": "Acme AI",
            "title": "ML Engineer",
            "description": "Python and PyTorch",
            "email_angle": "peer_warm",
            "recipient_name": "Alex",
            "use_llm": False,
        },
    )
    assert craft_res.status_code == 200
    crafted = craft_res.json()["outreach"]
    assert crafted["angle"] == "peer_warm"
    assert crafted["humanity_score"] >= 85.0
    assert "Hi Alex," in crafted["cold_email_body"]

    # Send Cold Email with explicit recipient + PDF attachment (skipping live DNS in offline unit test)
    monkeypatch.setattr(email_mod, "verify_domain_accepts_mail", lambda _d: (True, "mocked MX"))
    cfg.outreach_email.min_cooldown_seconds = 180

    # Pre-send deliverability check passes cleanly
    chk_res = client.post(
        "/api/outreach/check-deliverability",
        json={
            "to_email": "recruiter@acme.ai",
            "subject": "ML Engineer - Zahid",
            "body": "Hi there, quick note about the ML Engineer role at Acme.",
        },
    )
    assert chk_res.status_code == 200
    assert chk_res.json()["safe"] is True
    assert chk_res.json()["risk_level"] == "low"

    send_res = client.post(
        "/api/outreach/send",
        json={
            "to_email": "recruiter@acme.ai",
            "subject": "ML Engineer @ Acme AI",
            "body": "Hello, attaching my tailored resume.",
            "attachment_path": pdf_rel or None,
        },
    )
    assert send_res.status_code == 200
    assert send_res.json()["status"] == "sent"
    assert sent_messages[0]["login_pwd"] == "abcdefghijklmnop"
    assert sent_messages[1]["to"] == "recruiter@acme.ai"
    if pdf_rel:
        assert len(sent_messages[1]["attachments"]) == 1

    # Immediate second send must be blocked by cooldown (HTTP 429) to protect Gmail reputation
    burst_res = client.post(
        "/api/outreach/send",
        json={
            "to_email": "other@company.com",
            "subject": "Another role",
            "body": "Unique body text here.",
        },
    )
    assert burst_res.status_code == 429

    # Spam triggers & URL shorteners must be blocked (HTTP 400)
    cfg.outreach_email.min_cooldown_seconds = 0
    spam_res = client.post(
        "/api/outreach/send",
        json={
            "to_email": "noreply@company.com",
            "subject": "URGENT ACT NOW!!!",
            "body": "Click here: https://bit.ly/spam 100% free guaranteed interview!",
        },
    )
    assert spam_res.status_code == 400

    # Reusing identical email body across another recipient must be blocked
    dup_body_res = client.post(
        "/api/outreach/send",
        json={
            "to_email": "second@company.com",
            "subject": "ML Engineer @ Acme AI",
            "body": "Hello, attaching my tailored resume.",
        },
    )
    assert dup_body_res.status_code == 400

    # Delete stored App Password
    del_res = client.delete("/api/accounts/gmail")
    assert del_res.status_code == 200
    assert del_res.json()["gmail_configured"] is False

    # Save & delete Gemini API key in vault
    gem_save = client.post("/api/accounts/gemini", json={"api_key": "AQ.Abcdefghijklmnopqrstuvwxyz1234567890"})
    assert gem_save.status_code == 200
    assert gem_save.json()["gemini_vault_configured"] is True
    gem_del = client.delete("/api/accounts/gemini")
    assert gem_del.status_code == 200
    assert gem_del.json()["gemini_vault_configured"] is False

    # LinkedIn Anti-Bot Guard quota & safety check endpoints
    li_quota = client.get("/api/linkedin/quota")
    assert li_quota.status_code == 200
    assert li_quota.json()["max_weekly_connections"] >= 1

    li_safe = client.post(
        "/api/linkedin/check-safety",
        json={
            "profile_url": "https://www.linkedin.com/in/sarah-recruiter",
            "note": "Hi Sarah, applied for the ML Engineer role at Acme and built similar CV pipelines.",
            "allow_outside_hours": True,
        },
    )
    assert li_safe.status_code == 200
    assert li_safe.json()["safe"] is True
    assert li_safe.json()["normalized_profile_url"] == "https://www.linkedin.com/in/sarah-recruiter"

    li_bad = client.post(
        "/api/linkedin/send-connection",
        json={
            "profile_url": "https://www.linkedin.com/company/not-a-person",
            "note": "Test invite",
            "allow_outside_hours": True,
        },
    )
    assert li_bad.status_code == 400


def test_gui_function_toggles_and_action_endpoints(tmp_path: Path, monkeypatch) -> None:
    cfg = _setup_isolated_ui(tmp_path, monkeypatch)
    # Use a temporary copy of settings.yaml inside tmp_path so real workspace config stays untouched
    settings_dir = tmp_path / "config"
    settings_dir.mkdir(parents=True, exist_ok=True)
    real_settings = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    (settings_dir / "settings.yaml").write_text(
        real_settings.read_text(encoding="utf-8"), encoding="utf-8"
    )
    real_filters = Path(__file__).resolve().parent.parent / "config" / "filters.yaml"
    (settings_dir / "filters.yaml").write_text(
        real_filters.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setenv("ROUTING_MODE", cfg.llm.routing_mode)
    monkeypatch.setenv("EXECUTION_MODE", cfg.automation.execution_mode)
    monkeypatch.setenv("MAX_DAILY_APPLICATIONS", str(cfg.automation.max_daily_applications))

    client = TestClient(ui_server.app)

    # 1. GET /api/controls returns all toggle switches & sources
    ctrl_res = client.get("/api/controls")
    assert ctrl_res.status_code == 200
    ctrl = ctrl_res.json()
    assert ctrl["execution_mode"] == "review-each"
    assert "linkedin" in ctrl["available_sources"]

    # 2. POST /api/controls updates toggles, numeric limits, and source list cleanly
    upd_res = client.post(
        "/api/controls",
        json={
            "routing_mode": "local_only",
            "min_llm_fit_score": 8.0,
            "target_ats_score": 82.0,
            "max_tailor_retries": 4,
            "max_jobs_per_scan": 90,
            "execution_mode": "auto-submit",
            "use_stealth": False,
            "strict_fact_verification": False,
            "linkedin_enforce_active_hours": False,
            "linkedin_active_hour_start": 9,
            "linkedin_active_hour_end": 18,
            "linkedin_max_daily_connections": 5,
            "email_verify_recipient_domain": False,
            "email_duplicate_recipient_cooldown_days": 21,
            "always_write_csv_backup": False,
            "worksheet_name": "ML_Applications",
            "enabled_sources": ["greenhouse", "remoteok", "url_queue"],
        },
    )
    assert upd_res.status_code == 200
    updated = upd_res.json()
    assert updated["routing_mode"] == "local_only"
    assert updated["min_llm_fit_score"] == 8.0
    assert updated["target_ats_score"] == 82.0
    assert updated["max_tailor_retries"] == 4
    assert updated["max_jobs_per_scan"] == 90
    assert updated["execution_mode"] == "auto-submit"
    assert updated["use_stealth"] is False
    assert updated["linkedin_enforce_active_hours"] is False
    assert updated["linkedin_active_hour_start"] == 9
    assert updated["linkedin_active_hour_end"] == 18
    assert updated["linkedin_max_daily_connections"] == 5
    assert updated["email_duplicate_recipient_cooldown_days"] == 21
    assert updated["worksheet_name"] == "ML_Applications"
    assert updated["enabled_sources"] == ["greenhouse", "remoteok", "url_queue"]
    saved_settings_text = (settings_dir / "settings.yaml").read_text(encoding="utf-8")
    assert "execution_mode: auto-submit" in saved_settings_text
    assert "worksheet_name: ML_Applications" in saved_settings_text

    # Invalid routing mode returns 400
    bad_ctrl = client.post("/api/controls", json={"routing_mode": "invalid_mode"})
    assert bad_ctrl.status_code == 400

    # 2b. Job type toggle (all <-> remote_only <-> hybrid <-> onsite) persists to filters.yaml & affects scan
    html_res = client.get("/")
    assert html_res.status_code == 200
    for marker in ("scanRemoteOnlyToggle", "ctrlRemoteOnly", "scanJobTypeToggle", "ctrlJobTypeToggle"):
        assert marker in html_res.text

    assert client.post("/api/controls", json={"job_type_filter": "all"}).json()["job_type_filter"] == "all"
    remote_upd = client.post("/api/controls", json={"remote_only": True})
    assert remote_upd.status_code == 200
    assert remote_upd.json()["remote_only"] is True
    assert remote_upd.json()["job_type_filter"] == "remote_only"
    filters_text = (settings_dir / "filters.yaml").read_text(encoding="utf-8")
    assert "remote_only: true" in filters_text
    assert "job_type_filter: remote_only" in filters_text

    # Toggle back to All Jobs
    all_upd = client.post("/api/controls", json={"job_type_filter": "all"})
    assert all_upd.status_code == 200
    assert all_upd.json()["remote_only"] is False
    assert all_upd.json()["job_type_filter"] == "all"

    # Invalid job_type_filter returns 400
    assert client.post("/api/controls", json={"job_type_filter": "moon_base"}).status_code == 400

    # 2c. Experience levels, recency, exclusions & unlisted YoE/salary toggles persist to filters.yaml
    for marker in ("scanDatePosted", "scanExpLevels", "scanExcludeKw", "scanIncludeUnlistedExp", "scanIncludeUnlistedSalary"):
        assert marker in html_res.text

    adv_ctrl = client.post(
        "/api/controls",
        json={
            "experience_levels": ["mid", "senior"],
            "date_posted_max_days": 7,
            "exclude_keywords": ["PHP", "Clearance"],
            "include_unlisted_experience": False,
            "include_unlisted_salary": False,
        },
    )
    assert adv_ctrl.status_code == 200
    adv_data = adv_ctrl.json()
    assert adv_data["experience_levels"] == ["mid", "senior"]
    assert adv_data["date_posted_max_days"] == 7
    assert adv_data["exclude_keywords"] == ["PHP", "Clearance"]
    assert adv_data["include_unlisted_experience"] is False
    assert adv_data["include_unlisted_salary"] is False

    # Reset filters back to open defaults cleanly
    client.post(
        "/api/controls",
        json={
            "experience_levels": [],
            "date_posted_max_days": 0,
            "exclude_keywords": [],
            "include_unlisted_experience": True,
            "include_unlisted_salary": True,
        },
    )

    # 3. /api/actions/apply spawns background apply cleanly (mock Popen so no Chrome opens)
    launched_cmds: list[list[str]] = []

    class _DummyProc:
        pid = 12345

    monkeypatch.setattr(
        ui_server.subprocess,
        "Popen",
        lambda cmd, **_kwargs: launched_cmds.append(list(cmd)) or _DummyProc(),
    )
    apply_res = client.post(
        "/api/actions/apply",
        json={"url": "https://boards.greenhouse.io/acme/jobs/123", "auto_submit": True},
    )
    assert apply_res.status_code == 200
    assert apply_res.json()["mode"] == "auto-submit"
    assert "--auto-submit" in launched_cmds[0]

    # 4. /api/actions/ollama/start handles online / local detection gracefully
    monkeypatch.setattr(ui_server.OllamaLLMClient, "_http_endpoint_reachable", lambda *_a: True)
    monkeypatch.setattr(ui_server.OllamaLLMClient, "list_ollama_models", staticmethod(lambda _u: ["qwen4:35b-a3b"]))
    ollama_ok = client.post("/api/actions/ollama/start")
    assert ollama_ok.status_code == 200
    assert ollama_ok.json()["status"] == "already_online"


def test_queue_add_keep_remove_and_start_apply_tailor_flow(tmp_path: Path, monkeypatch) -> None:
    cfg = _setup_isolated_ui(tmp_path, monkeypatch)
    monkeypatch.setattr(
        ui_server,
        "resolve_path",
        lambda p: (tmp_path / p).resolve() if not Path(p).is_absolute() else Path(p),
    )
    client = TestClient(ui_server.app)

    # 1. Add 3 structured jobs to the apply queue
    add_res = client.post(
        "/api/url-queue",
        json={
            "items": [
                {
                    "url": "https://boards.greenhouse.io/alpha/jobs/1",
                    "company": "Alpha AI",
                    "title": "Machine Learning Engineer",
                    "description": "Python, PyTorch, Computer Vision, and SQL.",
                },
                {
                    "url": "https://jobs.lever.co/beta/2",
                    "company": "Beta Vision",
                    "title": "Computer Vision Engineer",
                    "description": "Python, PyTorch, Data Annotation, ArcGIS Pro.",
                },
                {
                    "url": "https://apply.workable.com/gamma/j/3",
                    "company": "Gamma Sec",
                    "title": "Security Analyst",
                    "description": "Cybersecurity, Malware Forensics, Python.",
                },
            ]
        },
    )
    assert add_res.status_code == 200
    assert len(add_res.json()["items"]) == 3

    # 2. Toggle second job to SKIP (keep=False) and permanently REMOVE third job
    skip_res = client.post(
        "/api/url-queue/toggle",
        json={"url": "https://jobs.lever.co/beta/2", "keep": False},
    )
    assert skip_res.status_code == 200
    items_after_skip = {i["url"]: i for i in skip_res.json()["items"]}
    assert items_after_skip["https://jobs.lever.co/beta/2"]["keep"] is False

    # fetch_url_queue must also respect keep=False
    discovered_kept = JobDiscoveryService(cfg).fetch_url_queue(cfg.paths.url_queue)
    assert [j.company for j in discovered_kept] == ["Alpha AI", "Gamma Sec"]

    rm_res = client.post(
        "/api/url-queue/toggle",
        json={"url": "https://apply.workable.com/gamma/j/3", "remove": True},
    )
    assert rm_res.status_code == 200
    assert len(rm_res.json()["items"]) == 2

    # 3. Start Apply -> tailors resume + outreach responses ONLY for KEPT jobs (Alpha AI)
    apply_res = client.post(
        "/api/url-queue/start-apply",
        json={"use_llm": False, "email_angle": "hiring_manager", "launch_browser_apply": False},
    )
    assert apply_res.status_code == 200
    apply_data = apply_res.json()
    assert apply_data["processed_count"] == 1
    assert apply_data["results"][0]["job"]["company"] == "Alpha AI"
    assert apply_data["results"][0]["fact_check"]["passed"] is True
    assert "Machine Learning Engineer" in apply_data["results"][0]["outreach"]["cold_email_subject"]
    assert apply_data["items"][0]["status"] == "TAILORED"

    # If remaining kept job is also toggled Skip -> Start Apply rejects cleanly (400)
    client.post(
        "/api/url-queue/toggle",
        json={"url": "https://boards.greenhouse.io/alpha/jobs/1", "keep": False},
    )
    none_kept = client.post("/api/url-queue/start-apply", json={"use_llm": False})
    assert none_kept.status_code == 400


def test_apply_strategy_channels_and_recruiter_email_detection(tmp_path: Path, monkeypatch) -> None:
    cfg = _setup_isolated_ui(tmp_path, monkeypatch)
    settings_dir = tmp_path / "config"
    settings_dir.mkdir(parents=True, exist_ok=True)
    real_settings = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    (settings_dir / "settings.yaml").write_text(
        real_settings.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(
        ui_server,
        "resolve_path",
        lambda p: (tmp_path / p).resolve() if not Path(p).is_absolute() else Path(p),
    )
    client = TestClient(ui_server.app)

    # 1. User persists apply_strategy via /api/controls
    upd = client.post(
        "/api/controls",
        json={
            "apply_cold_email": True,
            "apply_cold_email_auto_send": False,
            "apply_portal_fill": True,
            "apply_linkedin_connect": True,
            "apply_linkedin_message": True,
        },
    )
    assert upd.status_code == 200
    assert upd.json()["apply_linkedin_message"] is True
    assert "linkedin_message: true" in (settings_dir / "settings.yaml").read_text(encoding="utf-8")

    # 2. Enqueue a job with recruiter email + LinkedIn URL inside the JD text (and one without email)
    add_res = client.post(
        "/api/url-queue",
        json={
            "items": [
                {
                    "url": "https://boards.greenhouse.io/acme/jobs/701",
                    "company": "Acme Robotics",
                    "title": "Computer Vision Engineer",
                    "description": (
                        "Looking for Python, PyTorch, and Computer Vision.\n"
                        "Apply or email talent@acmerobotics.io.\n"
                        "Hiring lead: https://www.linkedin.com/in/jane-robotics\n"
                        "Privacy questions: privacy@acmerobotics.io"
                    ),
                },
                {
                    "url": "https://jobs.lever.co/noemail/702",
                    "company": "NoEmail Corp",
                    "title": "ML Engineer",
                    "description": "Python and SQL required. Automated portal only, noreply@noemail.com.",
                },
            ]
        },
    )
    assert add_res.status_code == 200

    # Mock external browser / subprocess launches so test stays 100% offline & fast
    li_calls: list[tuple[str, str]] = []

    class _MockLinkedInAgent:
        def __init__(self, **_kw):
            pass

        def send_connection(self, **kw):
            li_calls.append(("connect", kw["profile_url"]))
            return {"status": "drafted_paused", "profile_url": kw["profile_url"]}

        def send_message(self, **kw):
            li_calls.append(("message", kw["profile_url"]))
            return {"status": "drafted_paused", "profile_url": kw["profile_url"]}

    monkeypatch.setattr(ui_server, "LinkedInOutreachAgent", _MockLinkedInAgent)
    spawned_apply: list[list[str]] = []
    monkeypatch.setattr(
        ui_server.subprocess,
        "Popen",
        lambda cmd, **_kw: spawned_apply.append(list(cmd)),
    )

    # 3. Start Apply -> dispatches selected channels per job
    res = client.post("/api/url-queue/start-apply", json={"use_llm": False})
    assert res.status_code == 200
    data = res.json()
    assert data["processed_count"] == 2
    by_company = {r["job"]["company"]: r for r in data["results"]}

    acme = by_company["Acme Robotics"]
    assert acme["detected_recruiter_email"] == "talent@acmerobotics.io"
    assert "privacy@acmerobotics.io" not in acme["detected_recruiter_emails"]
    assert acme["detected_linkedin_profile"] == "https://www.linkedin.com/in/jane-robotics"
    assert acme["channel_actions"]["cold_email"]["status"] == "ready_for_send"
    assert acme["channel_actions"]["portal_fill"]["status"] == "queued_for_portal_fill"
    assert acme["channel_actions"]["linkedin_connect"]["status"] == "drafted_paused"
    assert acme["channel_actions"]["linkedin_message"]["status"] == "drafted_paused"

    noemail = by_company["NoEmail Corp"]
    assert noemail["detected_recruiter_email"] == ""
    assert noemail["channel_actions"]["cold_email"]["status"] == "skipped_no_recruiter_email"
    assert noemail["channel_actions"]["linkedin_connect"]["status"] == "awaiting_profile_url"
    assert ("connect", "https://www.linkedin.com/in/jane-robotics") in li_calls
    assert ("message", "https://www.linkedin.com/in/jane-robotics") in li_calls
    assert any("--mode" in c and "apply" in c for c in spawned_apply)

    # 4. Direct /api/linkedin/send-message endpoint works cleanly
    dm_res = client.post(
        "/api/linkedin/send-message",
        json={
            "profile_url": "https://www.linkedin.com/in/jane-robotics",
            "message": "Hi Jane, quick note about the Computer Vision Engineer role.",
            "allow_outside_hours": True,
        },
    )
    assert dm_res.status_code == 200
    assert dm_res.json()["status"] == "drafted_paused"

    # 5. Persisted tailored email drafts + Proceed & Send batch + /api/outreach/draft loader
    q_after = client.get("/api/url-queue").json()["items"]
    acme_q = next(i for i in q_after if i["company"] == "Acme Robotics")
    assert acme_q["email_status"] == "ready_for_send"
    assert acme_q["outreach_subject"]
    assert acme_q["outreach_body"]

    sent_calls: list[dict[str, str]] = []

    class _MockGmailSender:
        def __init__(self, **_kw):
            pass

        def send_email(self, **kw):
            sent_calls.append({"to": kw["to_email"], "subject": kw["subject"]})
            return {"status": "sent", "to": kw["to_email"], "from": "me@gmail.com"}

    monkeypatch.setattr(ui_server, "GmailSender", _MockGmailSender)
    batch_res = client.post(
        "/api/outreach/send-tailored-batch",
        json={
            "items": [
                {
                    "to_email": acme_q["recruiter_email"],
                    "subject": acme_q["outreach_subject"],
                    "body": acme_q["outreach_body"],
                    "attachment_path": acme_q["pdf_rel_path"] or None,
                    "job_url": acme_q["url"],
                }
            ]
        },
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["sent_count"] == 1
    assert sent_calls[0]["to"] == "talent@acmerobotics.io"

    q_sent = client.get("/api/url-queue").json()["items"]
    acme_sent = next(i for i in q_sent if i["company"] == "Acme Robotics")
    assert acme_sent["email_status"] == "sent"

    apps_rows = client.get("/api/applications").json()["applications"]
    acme_app = next(a for a in apps_rows if a["company"] == "Acme Robotics")
    assert "Cold Email Sent (talent@acmerobotics.io)" in acme_app["notes"]
    assert acme_app["outreach_rel_path"]
    draft_res = client.get(f"/api/outreach/draft?path={acme_app['outreach_rel_path']}")
    assert draft_res.status_code == 200
    assert draft_res.json()["cold_email_subject"]
    assert draft_res.json()["cold_email_body"]


def test_secure_remote_socket_tls_pairing_and_websocket(tmp_path: Path, monkeypatch) -> None:
    from cryptography import x509
    import pytest
    from starlette.websockets import WebSocketDisconnect
    from core.remote_access import SESSION_COOKIE_NAME, ensure_tls_certificate

    cfg = _setup_isolated_ui(tmp_path, monkeypatch)
    monkeypatch.setattr(
        ui_server,
        "resolve_path",
        lambda p: (tmp_path / p).resolve() if not Path(p).is_absolute() else Path(p),
    )

    # 1. Verify SAN TLS certificate generation for localhost + LAN IP + Tailscale DNS/IP
    cert_path, key_path = ensure_tls_certificate(
        cert_path=tmp_path / "certs" / "applyforge.crt",
        key_path=tmp_path / "certs" / "applyforge.key",
        extra_ips=["192.168.1.50", "100.96.96.21"],
        extra_dns=["desktop-test.taile34266.ts.net"],
    )
    assert cert_path.exists() and key_path.exists()
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "desktop-test.taile34266.ts.net" in san.get_values_for_type(x509.DNSName)
    assert "100.96.96.21" in [str(ip) for ip in san.get_values_for_type(x509.IPAddress)]

    client = TestClient(ui_server.app)

    # 2. Fetch remote links & pairing token cleanly from localhost
    info_res = client.get("/api/remote/info")
    assert info_res.status_code == 200
    token = info_res.json()["pairing_token"]
    assert len(token) >= 20
    assert any("?pair=" in l["url"] for l in info_res.json()["links"])

    # 3. Simulate remote mobile device (X-Forwarded-For) WITHOUT token -> rejected (401)
    unauth_api = client.get("/api/controls", headers={"X-Forwarded-For": "100.96.96.88"})
    assert unauth_api.status_code == 401
    unauth_html = client.get("/", headers={"X-Forwarded-For": "100.96.96.88"})
    assert unauth_html.status_code == 401
    assert "ApplyForge Remote Socket" in unauth_html.text

    # 4. Pair via mobile ?pair=<token> link -> issues signed HttpOnly cookie
    pair_res = client.get(f"/?pair={token}", headers={"X-Forwarded-For": "100.96.96.88"})
    assert pair_res.status_code == 200
    assert SESSION_COOKIE_NAME in client.cookies

    # Paired remote mobile client can now access protected endpoints cleanly
    authed_api = client.get("/api/controls", headers={"X-Forwarded-For": "100.96.96.88"})
    assert authed_api.status_code == 200

    # 5. Unauthorized remote WebSocket closes with 4401
    remote_client = TestClient(ui_server.app)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with remote_client.websocket_connect("/ws/remote", headers={"X-Forwarded-For": "100.96.96.88"}):
            pass
    assert exc_info.value.code == 4401

    # 6. Authenticated WebSocket connects, receives state, pings, and toggles controls live
    with remote_client.websocket_connect(
        f"/ws/remote?token={token}",
        headers={"X-Forwarded-For": "100.96.96.88"},
    ) as ws:
        init_frame = ws.receive_json()
        assert init_frame["type"] == "state"
        assert init_frame["connected_clients"] >= 1

        ws.send_json({"action": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"

        ws.send_json({"action": "toggle_control", "patch": {"apply_linkedin_connect": True}})
        upd_frame = ws.receive_json()
        assert upd_frame["type"] == "controls_updated"
        assert upd_frame["controls"]["apply_linkedin_connect"] is True

    # 7. Token rotation invalidates old tokens immediately
    rot = client.post("/api/remote/rotate-token")
    assert rot.status_code == 200
    assert rot.json()["pairing_token"] != token
    stale_check = client.get("/api/controls", headers={"X-Forwarded-For": "100.96.96.88", "X-ApplyForge-Token": token})
    assert stale_check.status_code == 401


def test_multi_profile_complete_isolation(tmp_path: Path, monkeypatch) -> None:
    import core.config as cfg_mod
    import core.credentials_vault as vault_mod
    import core.profiles as prof_mod
    from core.credentials_vault import CredentialsVault

    real_root = Path(__file__).resolve().parent.parent
    for sub in ("config/settings.yaml", "config/filters.yaml", "profile/canonical_resume.yaml", "templates/resume_ats.html.j2"):
        dst = tmp_path / sub
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((real_root / sub).read_text(encoding="utf-8"), encoding="utf-8")

    # Point workspace ROOT_DIR cleanly to tmp_path across config, profiles, vault, and UI server
    monkeypatch.setattr(cfg_mod, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(prof_mod, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(ui_server, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(cfg_mod, "resolve_path", lambda p: Path(p) if Path(p).is_absolute() else (tmp_path / p).resolve())
    monkeypatch.setattr(ui_server, "resolve_path", lambda p: Path(p) if Path(p).is_absolute() else (tmp_path / p).resolve())
    monkeypatch.setattr(vault_mod, "resolve_path", lambda p: Path(p) if Path(p).is_absolute() else (tmp_path / p).resolve())
    monkeypatch.delenv("APPLYFORGE_PROFILE", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ROUTING_MODE", "hybrid")
    monkeypatch.setenv("EXECUTION_MODE", "review-each")

    store: dict[tuple[str, str], str] = {}

    class _FakeKeyring:
        @staticmethod
        def set_password(service: str, user: str, pwd: str) -> None:
            store[(service, user)] = pwd

        @staticmethod
        def get_password(service: str, user: str) -> str | None:
            return store.get((service, user))

        @staticmethod
        def delete_password(service: str, user: str) -> None:
            store.pop((service, user), None)

        @staticmethod
        def get_keyring():
            return _FakeKeyring()

    monkeypatch.setattr(CredentialsVault, "_get_keyring", staticmethod(lambda: _FakeKeyring()))

    # Clear cached config loader & auth state
    ui_server._AUTH_MANAGERS.clear()
    cfg_mod.load_app_config.cache_clear()
    client = TestClient(ui_server.app)

    # 1. Create isolated custom profile "CyberOps"
    create_res = client.post(
        "/api/profiles",
        json={
            "name": "CyberOps",
            "full_name": "Ali Khan",
            "email": "ali@cyberops.dev",
            "activate": True,
        },
    )
    assert create_res.status_code == 200
    assert create_res.json()["active_profile"] == "cyberops"

    # 2. Separate credentials in Windows Credential Manager namespace
    assert client.post(
        "/api/accounts/gmail",
        json={"gmail_address": "ali@cyberops.dev", "app_password": "abcd efgh ijkl mnop"},
    ).status_code == 200
    assert client.post(
        "/api/accounts/gemini",
        json={"api_key": "AQ.CyberOpsIsolatedGeminiKey123456"},
    ).status_code == 200
    assert ("ApplyForge.cyberops.Gmail", "ali@cyberops.dev") in store
    assert ("ApplyForge.cyberops.Gemini", "default") in store

    # 3. Separate URL Queue & Tracker DB entries
    client.post(
        "/api/url-queue",
        json={
            "items": [
                {
                    "url": "https://jobs.lever.co/cyberops/1",
                    "company": "CyberOps Corp",
                    "title": "SOC Engineer",
                    "description": "Python, Cybersecurity, SIEM.",
                }
            ]
        },
    )
    tailor_res = client.post("/api/url-queue/start-apply", json={"use_llm": False})
    assert tailor_res.status_code == 200
    assert tailor_res.json()["results"][0]["job"]["company"] == "CyberOps Corp"
    assert len(client.get("/api/applications").json()["applications"]) == 1

    # 4. Separate Controls / Function Toggles & Settings
    ctrl_upd = client.post(
        "/api/controls",
        json={"execution_mode": "auto-submit", "enabled_sources": ["workable"]},
    )
    assert ctrl_upd.status_code == 200
    assert ctrl_upd.json()["execution_mode"] == "auto-submit"

    # 5. Switch back to "default" -> NOTHING from CyberOps leaks into default!
    sw_default = client.post("/api/profiles/switch", json={"slug": "default"})
    assert sw_default.status_code == 200
    assert sw_default.json()["active_profile"] == "default"
    assert client.get("/api/accounts/status").json()["gmail_address"] != "ali@cyberops.dev"
    assert client.get("/api/accounts/status").json()["gemini_vault_configured"] is False
    assert client.get("/api/url-queue").json()["items"] == []
    assert client.get("/api/applications").json()["applications"] == []
    assert client.get("/api/controls").json()["execution_mode"] == "review-each"

    # 6. Switch back to "cyberops" -> CyberOps state, queue, apps, vault & toggles are intact!
    assert client.post("/api/profiles/switch", json={"slug": "cyberops"}).status_code == 200
    assert client.get("/api/accounts/status").json()["gmail_address"] == "ali@cyberops.dev"
    assert client.get("/api/accounts/status").json()["gemini_vault_configured"] is True
    assert len(client.get("/api/url-queue").json()["items"]) == 1
    assert len(client.get("/api/applications").json()["applications"]) == 1
    assert client.get("/api/controls").json()["execution_mode"] == "auto-submit"
    assert client.get("/api/controls").json()["enabled_sources"] == ["workable"]

    # 7. Deleting "default" is blocked; deleting "cyberops" removes its directory & falls back to default
    assert client.delete("/api/profiles/default").status_code == 400
    del_res = client.delete("/api/profiles/cyberops")
    assert del_res.status_code == 200
    assert del_res.json()["active_profile"] == "default"
    assert not (tmp_path / "profiles" / "cyberops").exists()
