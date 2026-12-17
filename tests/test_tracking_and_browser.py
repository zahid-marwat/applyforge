"""Tests for SQLite deduplication, CSV fallback, browser safety rules, and PDF HTML rendering."""

from __future__ import annotations

import json
from pathlib import Path

from automation.browser_session import BrowserSessionManager
from core.ats_scorer import ATSScorer
from core.config import load_app_config, load_canonical_resume
from core.job_discovery import JobDiscoveryService, detect_portal
from core.models import ApplicationRecord, ApplicationStatus, JobPosting, PortalType
from core.outreach_generator import OutreachGenerator
from core.pdf_generator import PDFGenerator
from core.tailor import ResumeTailor
from tracking.sheets_logger import ApplicationTracker


def test_sqlite_deduplication_and_csv_fallback(tmp_path: Path) -> None:
    cfg = load_app_config().model_copy(deep=True)
    cfg.paths.database = str(tmp_path / "applied_jobs.db")
    cfg.paths.csv_fallback_path = str(tmp_path / "applications.csv")
    cfg.tracking.enable_google_sheets = False

    tracker = ApplicationTracker(cfg)
    job = JobPosting(
        url="https://boards.greenhouse.io/vertex/jobs/555?utm_source=linkedin",
        title="Staff AI Engineer",
        company="Vertex",
        location="Remote",
        portal=PortalType.GREENHOUSE,
        requisition_id="REQ-555",
    )
    assert tracker.is_duplicate(job) is False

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
            status=ApplicationStatus.SUBMITTED,
            tailored_ats_score=89.5,
        )
    )

    # Same job with different tracking params or same req ID or same company+role must dedup
    dup_by_url = job.model_copy(update={"url": "https://boards.greenhouse.io/vertex/jobs/555"})
    dup_by_req = JobPosting(
        url="https://boards.greenhouse.io/vertex/jobs/999",
        title="Different Title",
        company="Vertex",
        portal=PortalType.GREENHOUSE,
        requisition_id="REQ-555",
    )
    dup_by_hash = JobPosting(
        url="https://other.site/job/1",
        title="Staff AI Engineer",
        company="Vertex",
        portal=PortalType.LEVER,
    )

    assert tracker.is_duplicate(dup_by_url) is True
    assert tracker.is_duplicate(dup_by_req) is True
    assert tracker.is_duplicate(dup_by_hash) is True
    assert tracker.count_submitted_today() == 1
    assert (tmp_path / "applications.csv").exists()


def test_browser_auto_submit_safeguards(tmp_path: Path) -> None:
    cfg = load_app_config().model_copy(deep=True)
    cfg.paths.database = str(tmp_path / "applied_jobs.db")
    cfg.paths.csv_fallback_path = str(tmp_path / "applications.csv")
    cfg.env.chrome_user_data_dir = str(tmp_path / "chrome_profile")
    cfg.automation.auto_submit_min_ats_score = 85.0
    cfg.automation.auto_submit_whitelisted_portals = ["greenhouse", "lever"]

    tracker = ApplicationTracker(cfg)
    session = BrowserSessionManager(config=cfg, tracker=tracker)

    # review-each never auto-submits
    assert session.should_auto_submit(portal="greenhouse", tailored_ats_score=95.0, cli_execution_mode="review-each") is False
    # non-whitelisted portal (linkedin) never auto-submits
    assert session.should_auto_submit(portal="linkedin", tailored_ats_score=95.0, cli_execution_mode="auto-submit") is False
    # below ATS threshold never auto-submits
    assert session.should_auto_submit(portal="greenhouse", tailored_ats_score=82.0, cli_execution_mode="auto-submit") is False
    # whitelisted + >= threshold + auto-submit mode -> True
    assert session.should_auto_submit(portal="greenhouse", tailored_ats_score=88.0, cli_execution_mode="auto-submit") is True


def test_pdf_generator_renders_ats_html() -> None:
    cfg = load_app_config()
    canonical = load_canonical_resume()
    tailored = ResumeTailor.build_deterministic_tailored(canonical, ["Python", "PyTorch"])
    pdf_gen = PDFGenerator(cfg)

    html = pdf_gen.render_html(canonical=canonical, tailored=tailored)
    assert canonical.personal["full_name"] in html
    assert "Airloop" in html
    assert "National University of Sciences and Technology (NUST)" in html


def test_portal_detection_url_queue_and_outreach_fallback(tmp_path: Path) -> None:
    assert detect_portal("https://boards.greenhouse.io/acme/jobs/1") == PortalType.GREENHOUSE
    assert detect_portal("https://jobs.lever.co/scaleai/abc") == PortalType.LEVER
    assert detect_portal("https://nvidia.wd5.myworkdayjobs.com/site/job/1") == PortalType.WORKDAY
    assert detect_portal("https://www.linkedin.com/jobs/view/123456") == PortalType.LINKEDIN
    assert detect_portal("https://www.indeed.com/viewjob?jk=abc123") == PortalType.INDEED

    queue_file = tmp_path / "url_queue.json"
    queue_file.write_text(
        json.dumps(
            [
                {
                    "url": "https://jobs.lever.co/acme/123",
                    "title": "Staff AI Engineer",
                    "company": "Acme",
                    "location": "Remote",
                    "description": "Need Python, FastAPI, Playwright, and Kubernetes.",
                }
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_app_config().model_copy(deep=True)
    cfg.paths.outreach_output_dir = str(tmp_path / "outreach")
    discovery = JobDiscoveryService(cfg)
    jobs = discovery.fetch_url_queue(queue_file)
    assert len(jobs) == 1
    assert jobs[0].portal == PortalType.LEVER

    canonical = load_canonical_resume()
    report = ATSScorer().evaluate(jd_text=jobs[0].description, canonical=canonical)
    draft = OutreachGenerator._deterministic_fallback(
        job=jobs[0], canonical=canonical, ats_report=report
    )
    assert "Staff AI Engineer" in draft.cold_email_subject
    assert len(draft.linkedin_connection_note) <= 280


def test_expanded_recruiting_platforms_detection_adapters_and_parsers(monkeypatch) -> None:
    from automation.portal_adapters import ADAPTER_MAP
    from automation.portal_adapters.ashby import AshbyAdapter
    from automation.portal_adapters.bamboohr import BambooHRAdapter
    from automation.portal_adapters.indeed import IndeedAdapter
    from automation.portal_adapters.smartrecruiters import SmartRecruitersAdapter
    from automation.portal_adapters.workable import WorkableAdapter

    assert detect_portal("https://jobs.ashbyhq.com/openai/123") == PortalType.ASHBY
    assert detect_portal("https://jobs.smartrecruiters.com/Visa/456") == PortalType.SMARTRECRUITERS
    assert detect_portal("https://apply.workable.com/huggingface/j/ABC/") == PortalType.WORKABLE
    assert detect_portal("https://acme.bamboohr.com/careers/77") == PortalType.BAMBOOHR
    assert detect_portal("https://remoteok.com/remote-jobs/99") == PortalType.REMOTEOK
    assert detect_portal("https://remotive.com/remote-jobs/software-dev/1") == PortalType.REMOTIVE
    assert detect_portal("https://weworkremotely.com/remote-jobs/acme-ml") == PortalType.WEWORKREMOTELY
    assert detect_portal("https://wellfound.com/jobs/12345") == PortalType.WELLFOUND
    assert detect_portal("https://www.glassdoor.com/job-listing/123") == PortalType.GLASSDOOR
    assert detect_portal("https://my.greenhouse.io/jobs?salary=more_than_40k") == PortalType.GREENHOUSE
    assert detect_portal("https://www.smartr.me/home?ftux=true") == PortalType.SMARTRECRUITERS
    assert detect_portal("https://www.workingnomads.com/jobs/it-service-specialist-mural") == PortalType.WORKINGNOMADS
    assert detect_portal("https://taraki-search.careers-page.com/") == PortalType.CAREERS_PAGE
    assert detect_portal("https://www.xing.com/jobs/search?keywords=python") == PortalType.XING
    assert detect_portal("https://snaphunt.com/candidateDashboard") == PortalType.SNAPHUNT
    assert detect_portal("https://work.turing.com/jobs") == PortalType.TURING
    assert detect_portal("https://refer.micro1.ai/m/refer/xyz") == PortalType.MICRO1

    assert ADAPTER_MAP[PortalType.ASHBY] is AshbyAdapter
    assert ADAPTER_MAP[PortalType.WORKABLE] is WorkableAdapter
    assert ADAPTER_MAP[PortalType.SMARTRECRUITERS] is SmartRecruitersAdapter
    assert ADAPTER_MAP[PortalType.BAMBOOHR] is BambooHRAdapter
    assert ADAPTER_MAP[PortalType.INDEED] is IndeedAdapter

    class _FakeResp:
        def __init__(self, payload=None, text=""):
            self._payload = payload
            self.text = text

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def fake_get(url, **_kwargs):
        if "api.ashbyhq.com" in url:
            return _FakeResp({"jobs": [{"id": "a1", "title": "ML Engineer", "jobUrl": "https://jobs.ashbyhq.com/openai/a1", "descriptionPlain": "Python PyTorch", "isRemote": True}]})
        if "api.smartrecruiters.com" in url and "/postings?" in url:
            return _FakeResp({"content": [{"id": "sr1", "name": "Data Analyst", "location": {"city": "Remote", "country": "US"}, "company": {"name": "Visa"}}]})
        if "apply.workable.com" in url:
            return _FakeResp({"jobs": [{"shortcode": "WK1", "title": "AI Engineer", "url": "https://apply.workable.com/acme/j/WK1/", "telecommuting": True, "description": "<p>Python</p>"}]})
        if "bamboohr.com" in url:
            return _FakeResp({"result": [{"id": "88", "jobOpeningName": "Security Analyst", "departmentLabel": "InfoSec", "isRemote": True, "location": {}}]})
        if "remoteok.com" in url:
            return _FakeResp([{"legal": "notice"}, {"id": "rok1", "position": "ML Ops", "company": "RokCo", "url": "https://remoteok.com/1", "tags": ["python"], "description": "<p>PyTorch</p>"}])
        if "remotive.com" in url:
            return _FakeResp({"jobs": [{"id": "rem1", "title": "Python Engineer", "company_name": "RemCo", "candidate_required_location": "Worldwide", "url": "https://remotive.com/1", "description": "<p>SQL</p>"}]})
        if "weworkremotely.com" in url:
            rss = "<rss><channel><item><title>WWRCo: ML Lead</title><link>https://weworkremotely.com/remote-jobs/1</link><description>Python</description></item></channel></rss>"
            return _FakeResp(text=rss)
        if "workingnomads.com/api/exposed_jobs" in url:
            return _FakeResp([
                {"url": "https://www.workingnomads.com/jobs/ml-dev", "title": "ML Python Engineer", "company_name": "NomadAI", "category_name": "Development", "tags": "python,ai", "location": "Remote", "description": "<p>Python ML</p>", "pub_date": "2026-06-01"},
                {"url": "https://www.workingnomads.com/jobs/writer", "title": "Content Writer", "company_name": "OtherCo", "category_name": "Writing", "tags": "copywriting", "location": "Remote", "description": "<p>Blog posts</p>"},
            ])
        if "api.manatal.com/open/v3/career-page/taraki-search/jobs" in url:
            return _FakeResp({
                "count": 1,
                "results": [
                    {"id": 901, "hash": "abc123", "position_name": "AI Engineer", "description": "<p>Build LLM agents</p>", "location_display": "Remote", "is_remote": True}
                ],
            })
        raise AssertionError(f"Unexpected URL {url}")

    import core.job_discovery as jd_mod
    monkeypatch.setattr(jd_mod.httpx, "get", fake_get)

    svc = JobDiscoveryService()
    assert len(svc.fetch_ashby_board("openai")) == 1
    assert len(svc.fetch_smartrecruiters_company("Visa")) == 1
    assert len(svc.fetch_workable_account("acme")) == 1
    assert len(svc.fetch_bamboohr_board("acme")) == 1
    assert len(svc.fetch_remoteok(["python"])) == 1
    assert len(svc.fetch_remotive("python")) == 1
    assert len(svc.fetch_weworkremotely_rss("https://weworkremotely.com/categories/remote-programming-jobs.rss")) == 1
    wn_jobs = svc.fetch_workingnomads(["python"])
    assert len(wn_jobs) == 1 and wn_jobs[0].portal == PortalType.WORKINGNOMADS
    manatal_jobs = svc.fetch_manatal_career_page("https://taraki-search.careers-page.com/")
    assert len(manatal_jobs) == 1 and manatal_jobs[0].portal == PortalType.CAREERS_PAGE
    assert manatal_jobs[0].url == "https://taraki-search.careers-page.com/jobs/abc123"

    # Verify round-robin interleaving across multiple sources under max_jobs cap
    svc.config.discovery.enabled_sources = ["ashby", "remoteok", "workingnomads"]
    svc.config.discovery.ashby_boards = ["openai"]
    svc.config.discovery.remoteok_tags = ["python"]
    svc.config.discovery.workingnomads_keywords = ["python"]
    mixed = svc.scan_all(max_jobs=3)
    assert len(mixed) == 3
    assert {j.portal for j in mixed} == {PortalType.ASHBY, PortalType.REMOTEOK, PortalType.WORKINGNOMADS}


def test_nexthire_open_ats_fetchers_and_enterprise_portal_detection(monkeypatch) -> None:
    # Open tech ATS + enterprise portal detection
    assert detect_portal("https://acme.teamtailor.com/jobs/1") == PortalType.TEAMTAILOR
    assert detect_portal("https://acme.recruitee.com/o/ml-eng") == PortalType.RECRUITEE
    assert detect_portal("https://acme.pinpointhq.com/postings/1") == PortalType.PINPOINT
    assert detect_portal("https://www.comeet.com/jobs/acme/123") == PortalType.COMEET
    assert detect_portal("https://ats.rippling.com/acme/jobs/123") == PortalType.RIPPLING
    assert detect_portal("https://app.dover.com/jobs/acme") == PortalType.DOVER
    assert detect_portal("https://acme.applytojob.com/apply/abc") == PortalType.JAZZHR
    assert detect_portal("https://acme.zohorecruit.com/jobs/Careers") == PortalType.ZOHORECRUIT
    assert detect_portal("https://jobs.gem.com/acme/am-123") == PortalType.GEM
    assert detect_portal("https://fa-eu.oraclecloud.com/hcmUI/CandidateExperience") == PortalType.ORACLECLOUD
    assert detect_portal("https://careers-acme.icims.com/jobs/101/job") == PortalType.ICIMS
    assert detect_portal("https://acme.taleo.net/careersection/ex/jobdetail.ftl") == PortalType.TALEO
    assert detect_portal("https://acme.eightfold.ai/careers") == PortalType.EIGHTFOLD
    assert detect_portal("https://cdn.phenompeople.com/CareerConnect/ACME") == PortalType.PHENOM
    assert detect_portal("https://acme.darwinbox.in/ms/candidate/careers") == PortalType.DARWINBOX
    assert detect_portal("https://www.naukri.com/job-listings-123") == PortalType.NAUKRI
    assert detect_portal("https://www.instahyre.com/job-123") == PortalType.INSTAHYRE
    assert detect_portal("https://www.amazon.jobs/en/jobs/12345") == PortalType.AMAZON_JOBS

    class _FakeResp:
        def __init__(self, payload=None, text=""):
            self._payload = payload
            self.text = text

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    jsonld_html = (
        '<script type="application/ld+json">'
        '{"@type":"JobPosting","title":"AI Systems Engineer","url":"/apply/role-1",'
        '"hiringOrganization":{"name":"HostedCo"},"jobLocationType":"TELECOMMUTE",'
        '"description":"<p>Python and PyTorch</p>","datePosted":"2026-12-10"}'
        "</script>"
    )

    def fake_get(url, **_kwargs):
        if "teamtailor.com/jobs.rss" in url:
            return _FakeResp(text="<rss><channel><item><title>ML Eng</title><link>https://acme.teamtailor.com/jobs/1</link><description>Python</description></item></channel></rss>")
        if "recruitee.com/api/offers" in url:
            return _FakeResp({"offers": [{"id": 11, "title": "CV Engineer", "careers_url": "https://acme.recruitee.com/o/cv", "remote": True, "description": "<p>PyTorch</p>"}]})
        if "pinpointhq.com/postings.json" in url:
            return _FakeResp({"data": [{"id": 22, "title": "Data Lead", "url": "https://acme.pinpointhq.com/postings/22", "workplace_type": "remote", "description": "<p>SQL</p>"}]})
        if "comeet.co/careers-api" in url:
            return _FakeResp([{"uid": "c1", "name": "Applied Scientist", "url_active_page": "https://comeet.com/jobs/c1", "location": {"is_remote": True}, "details": [{"value": "<p>ML</p>"}]}])
        if "app.jazz.co/feeds/export/jobs" in url:
            return _FakeResp(text="<jobs><job><id>j1</id><title>Python Dev</title><url>https://acme.applytojob.com/apply/j1</url><remote>true</remote><description>Python</description></job></jobs>")
        if any(h in url for h in ("ats.rippling.com", "app.dover.com", "zohorecruit", "jobs.gem.com")):
            return _FakeResp(text=jsonld_html)
        raise AssertionError(f"Unexpected URL {url}")

    import core.job_discovery as jd_mod
    monkeypatch.setattr(jd_mod.httpx, "get", fake_get)

    svc = JobDiscoveryService()
    assert svc.fetch_teamtailor_board("acme")[0].portal == PortalType.TEAMTAILOR
    assert svc.fetch_recruitee_company("acme")[0].portal == PortalType.RECRUITEE
    assert svc.fetch_pinpoint_company("acme")[0].portal == PortalType.PINPOINT
    assert svc.fetch_comeet_company({"uid": "U1", "token": "T1"})[0].portal == PortalType.COMEET
    assert svc.fetch_rippling_board("acme")[0].portal == PortalType.RIPPLING
    assert svc.fetch_dover_board("acme")[0].portal == PortalType.DOVER
    assert svc.fetch_jazzhr_board("acme")[0].portal == PortalType.JAZZHR
    assert svc.fetch_zoho_recruit_board("https://acme.zohorecruit.com/jobs/Careers")[0].portal == PortalType.ZOHORECRUIT
    assert svc.fetch_gem_board("acme")[0].portal == PortalType.GEM


def test_linkedin_antibot_guard_caps_uniqueness_and_checkpoint(tmp_path: Path) -> None:
    from automation.browser_session import detect_linkedin_security_challenge
    from automation.linkedin_outreach import (
        LinkedInActionLedger,
        LinkedInSafetyGuard,
        normalize_linkedin_profile_url,
    )

    assert normalize_linkedin_profile_url("linkedin.com/in/jane-doe/?miniProfileUrn=123") == "https://www.linkedin.com/in/jane-doe"
    assert normalize_linkedin_profile_url("https://www.linkedin.com/company/acme/") == ""

    cfg = load_app_config().model_copy(deep=True)
    cfg.paths.database = str(tmp_path / "applied_jobs.db")
    cfg.linkedin_safety.enforce_active_hours = False
    cfg.linkedin_safety.max_hourly_connections = 2
    cfg.linkedin_safety.max_daily_connections = 3
    cfg.linkedin_safety.max_weekly_connections = 4
    cfg.linkedin_safety.min_cooldown_seconds = 300

    ledger = LinkedInActionLedger(cfg)
    guard = LinkedInSafetyGuard(config=cfg, ledger=ledger)

    # Clean note passes low risk
    ok = guard.inspect(
        profile_url="https://www.linkedin.com/in/jane-doe",
        note="Hi Jane, saw the ML Engineer opening at Acme. Built similar vision pipelines at Airloop.",
    )
    assert ok.safe is True
    assert len(ok.trimmed_note) <= cfg.linkedin_safety.max_note_chars

    # Note containing external URL or job-automation tell is blocked
    bad_url_note = guard.inspect(
        profile_url="https://www.linkedin.com/in/jane-doe",
        note="Hi Jane, see https://spam.example.com and my ApplyForge bot.",
    )
    assert bad_url_note.safe is False
    assert len(bad_url_note.blockers) >= 2

    # Record one sent invite -> immediate second invite hits cooldown & duplicate profile check
    now_ts = 1_700_000_000.0
    ledger.record_action(
        profile_url="https://www.linkedin.com/in/jane-doe",
        action_type="connect_note",
        status="sent",
        note_text="Hi Jane, saw your ML Engineer role at Acme.",
        sent_at_ts=now_ts,
    )

    dup_profile = guard.inspect(
        profile_url="https://www.linkedin.com/in/jane-doe",
        note="Hi Jane, completely unique follow-up note text here.",
        now_ts=now_ts + 400,
    )
    assert dup_profile.safe is False
    assert any("Already connected or sent invite" in b for b in dup_profile.blockers)

    dup_note = guard.inspect(
        profile_url="https://www.linkedin.com/in/john-smith",
        note="Hi Jane, saw your ML Engineer role at Acme.",
        now_ts=now_ts + 400,
    )
    assert dup_note.safe is False
    assert any("Identical connection note" in b for b in dup_note.blockers)

    burst_cooldown = guard.inspect(
        profile_url="https://www.linkedin.com/in/john-smith",
        note="Hi John, liked the infrastructure post you shared recently.",
        now_ts=now_ts + 30,
    )
    assert burst_cooldown.safe is False
    assert any("cooldown active" in b.lower() for b in burst_cooldown.blockers)

    # Weekly rolling cap across multiple spaced days (still within 7 days)
    ledger.record_action(
        profile_url="https://www.linkedin.com/in/p2",
        action_type="connect_note",
        status="sent",
        note_text="Unique note two",
        sent_at_ts=now_ts - 86400,
    )
    ledger.record_action(
        profile_url="https://www.linkedin.com/in/p3",
        action_type="connect_note",
        status="sent",
        note_text="Unique note three",
        sent_at_ts=now_ts - 172800,
    )
    ledger.record_action(
        profile_url="https://www.linkedin.com/in/p4",
        action_type="connect_note",
        status="sent",
        note_text="Unique note four",
        sent_at_ts=now_ts - 259200,
    )
    weekly_hit = guard.inspect(
        profile_url="https://www.linkedin.com/in/p5",
        note="Unique note five for weekly threshold test.",
        now_ts=now_ts + 400,
    )
    assert weekly_hit.safe is False
    assert any("Weekly rolling" in b for b in weekly_hit.blockers)

    # Security challenge / checkpoint detection
    class _FakeBodyLoc:
        def __init__(self, txt: str):
            self._txt = txt

        def inner_text(self, timeout: int = 2500) -> str:
            return self._txt

    class _FakePage:
        def __init__(self, url: str, body: str):
            self.url = url
            self._body = body

        def locator(self, _sel: str):
            return _FakeBodyLoc(self._body)

    assert detect_linkedin_security_challenge(_FakePage("https://www.linkedin.com/checkpoint/challenge/1", "")) is not None
    assert detect_linkedin_security_challenge(_FakePage("https://www.linkedin.com/in/alice", "You've reached the weekly invitation limit")) is not None
    assert detect_linkedin_security_challenge(_FakePage("https://www.linkedin.com/in/alice", "Senior ML Engineer at Acme")) is None


def test_windows_job_group_and_stack_launcher() -> None:
    import socket
    import subprocess
    import sys
    import time
    from scripts.launch_stack import WindowsJobGroup

    # 1. Verify OS Job Object terminates child processes when closed
    jg = WindowsJobGroup()
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    jg.assign(child)
    assert child.poll() is None
    jg.close_and_kill_all()
    assert child.wait(timeout=5) is not None

    # 2. Verify run.bat exists and references launch_stack.py
    root = Path(__file__).resolve().parent.parent
    bat_text = (root / "run.bat").read_text(encoding="utf-8")
    assert "launch_stack.py" in bat_text

    # 3. Verify launch_stack.py boots GUI + main.py together and shuts down cleanly on 'q'
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        gui_port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable,
            str(root / "scripts" / "launch_stack.py"),
            "--gui-port",
            str(gui_port),
            "--ollama-port",
            "11434",
            "--main-mode",
            "status",
            "--skip-ollama",
            "--no-browser",
            "--no-tls",
        ],
        cwd=str(root),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        # Wait up to 10s for GUI port to come up
        up = False
        for _ in range(40):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as chk:
                if chk.connect_ex(("127.0.0.1", gui_port)) == 0:
                    up = True
                    break
            time.sleep(0.25)
        assert up is True
        assert proc.stdin is not None
        proc.stdin.write("q\n")
        proc.stdin.flush()
        out, _ = proc.communicate(timeout=10)
        assert proc.returncode == 0
        assert "All managed processes closed." in out
        # Verify GUI port is no longer listening after quit
        time.sleep(0.3)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as chk_after:
            assert chk_after.connect_ex(("127.0.0.1", gui_port)) != 0
    finally:
        if proc.poll() is None:
            proc.kill()
