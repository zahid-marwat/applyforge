# ApplyForge

Production-grade, modular Python 3.11+ autonomous job-seeking and application platform combining multi-source job discovery, ATS keyword scoring, fact-checked dynamic PDF resume generation, humanized cold email & LinkedIn outreach, persistent-profile portal automation, mobile HTTPS+WSS remote control, and Google Sheets/SQLite telemetry.

## Key Capabilities

- **Strata Hybrid LLM Architecture (`core/llm_client.py`)**:
  - **Fast Tier (Local Qwen4 via Strata Engine)**: Routes high-volume JD relevance scoring and keyword extraction to local **Qwen4** running on **Strata** (`http://127.0.0.1:8095/v1` with split GGUF / PLE tables in `models/qwen4/`), falling back seamlessly to Gemini or deterministic heuristics if offline.
  - **Precision Tier (Cloud Gemini API)**: Routes hallucination-free resume tailoring, fact-check escalation, screening Q&A, and humanized outreach to Gemini (API key stored encrypted in Windows Credential Manager via `ApplyForge.Gemini` or `.env`).
- **Canonical Fact Guardrail & Opsec (`core/fact_verifier.py`, `core/tailor.py`)**: Diffs every tailored resume against `profile/canonical_resume.yaml`, rejecting invented companies, titles, dates, education, certifications, tools, or altered metrics—and automatically excludes meta job-automation repos (`ApplyForge`) from cold emails and application resumes.
- **Multi-Source Discovery & Interactive Apply Queue (`core/job_discovery.py`, `ui/templates/dashboard.html`)**:
  - Polls **Greenhouse, Lever, Ashby, Workable, SmartRecruiters, BambooHR, Workday, RemoteOK, Remotive, WeWorkRemotely, LinkedIn, Indeed**, and `data/url_queue.json`, deduplicating against `data/applied_jobs.db`.
  - Web GUI Queue lets you add roles/URLs, toggle **Keep / Skip** or **Remove** per job, and click **Start Apply** to tailor resumes and outreach across selected channels (`apply_strategy`):
    - **Cold Email Apply**: Auto-extracts recruiter emails from JDs, checks anti-spam & MX deliverability (`core/email_sender.py`), and drafts/sends via Gmail App Password in Windows Credential Manager.
    - **Portal Form Filling**: Opens persistent Chrome (`automation/browser_session.py`, `automation/portal_adapters/`) with `review-each` (default pause + screenshot) or opt-in `auto-submit`.
    - **LinkedIn Connection + Note & Direct Message (`automation/linkedin_outreach.py`)**: Enforces rolling weekly/daily/hourly caps, local active hours (`08:00–21:00`), SHA-256 note uniqueness, `200`-char limit trimming, organic profile scrolling/dwell, character-by-character typing pauses, and instant CAPTCHA/checkpoint circuit breakers.
- **One-Click Windows Stack & Mobile Secure Socket (`run.bat`, `core/remote_access.py`)**:
  - `run.bat` launches **Strata**, **GUI (`gui.py`)**, and **`main.py`** together inside an OS-level Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so closing the terminal cleanly stops every subprocess tree.
  - Built-in **TLS HTTPS + WSS WebSocket (`/ws/remote`)** with HMAC-signed `HttpOnly` session cookies and `?pair=<token>` mobile pairing links over **Tailscale**, **Home Wi-Fi LAN**, or optional **Tailscale Serve**.

---

## Repository Structure

```text
applyforge/
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── gui.py
├── main.py
├── run.bat
├── config/
│   ├── filters.yaml
│   └── settings.yaml
├── profile/
│   └── canonical_resume.yaml
├── models/
│   ├── README.md
│   └── qwen4/
├── templates/
│   └── resume_ats.html.j2
├── core/
│   ├── __init__.py
│   ├── ats_scorer.py
│   ├── config.py
│   ├── credentials_vault.py
│   ├── email_sender.py
│   ├── fact_verifier.py
│   ├── job_discovery.py
│   ├── llm_client.py
│   ├── models.py
│   ├── outreach_generator.py
│   ├── pdf_generator.py
│   ├── relevance_filter.py
│   ├── remote_access.py
│   └── tailor.py
├── automation/
│   ├── __init__.py
│   ├── browser_session.py
│   ├── linkedin_outreach.py
│   └── portal_adapters/
│       ├── __init__.py
│       ├── ashby.py
│       ├── bamboohr.py
│       ├── base.py
│       ├── greenhouse.py
│       ├── indeed.py
│       ├── lever.py
│       ├── linkedin.py
│       ├── smartrecruiters.py
│       ├── workable.py
│       └── workday.py
├── ui/
│   ├── __init__.py
│   ├── server.py
│   └── templates/
│       └── dashboard.html
├── scripts/
│   ├── compare_qwen4_vs_gemini.py
│   └── launch_stack.py
├── tracking/
│   ├── __init__.py
│   └── sheets_logger.py
├── credentials/
├── data/
├── output/
│   ├── resumes/
│   ├── outreach/
│   └── screenshots/
└── tests/
    ├── test_core_pipeline.py
    ├── test_tracking_and_browser.py
    └── test_ui.py
```

---

## 1. Installation

```powershell
# Python 3.11+ recommended (e.g. conda env py3120 or .venv)
python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
playwright install chromium
```

Copy `.env.example` to `.env`, then tailor `profile/canonical_resume.yaml`, `config/filters.yaml`, and `config/settings.yaml`:

```powershell
copy .env.example .env
```

---

## 2. Launching Everything (`run.bat` / GUI / CLI)

### One-Click Full Stack (Windows)
Starts **Strata** (`127.0.0.1:8095`), **ApplyForge Web GUI** (`https://127.0.0.1:8765`), and **`main.py`** together; closing the window (`[X]`, `Ctrl+C`, or `q`) closes all managed processes cleanly:

```bat
run.bat
```

Useful flags:
```bat
run.bat --restart-strata
run.bat --main-mode status
run.bat --no-tls --no-browser
```

### Web Control Center Only
```bash
python gui.py
# or: python main.py --mode ui
```

### CLI Modes
```bash
python main.py --mode scan
python main.py --mode tailor
python main.py --mode apply --review
python main.py --mode apply --auto-submit
python main.py --mode full --url "https://boards.greenhouse.io/example/jobs/123456" --review
python main.py --mode status
python main.py --mode bootstrap-chrome
```

---

## 3. Secure Mobile Remote Access (HTTPS + WSS)

When `remote_access.enabled: true` in `config/settings.yaml`, `gui.py` auto-generates a local RSA-2048 SHA-256 SAN TLS certificate in `data/certs/` covering `localhost`, your LAN IP, and your Tailscale IP/DNS, and exposes a pairing-token-protected `/ws/remote` WebSocket + HTTP UI:

1. Start `run.bat` or `python gui.py`.
2. Open **Accounts & Vault → Mobile Remote Control** (or click **Mobile Link** in the header).
3. Copy the **Tailscale Mobile HTTPS** or **Home Wi-Fi / LAN HTTPS** link (`https://<host>:8765/?pair=<token>`) and open it on your phone.
4. Optional: click **Enable Tailscale Trusted HTTPS** to expose a browser-trusted `https://<node>.ts.net/?pair=<token>` URL via `tailscale serve`.
5. Click **Rotate Pairing Token** anytime to immediately revoke paired mobile sessions.

---

## 4. Vaults, Chrome Profile & Google Sheets

- **LinkedIn & Portals (Zero Passwords on Disk)**: Click **Open Chrome Profile** in the GUI (or run `python main.py --mode bootstrap-chrome`) and sign in once inside Chrome (`data/chrome_profile`). Sessions stay encrypted in Windows DPAPI cookies.
- **Gemini & Gmail App Password Vaults**: In the GUI **Accounts & Vault** tab, store your `GEMINI_API_KEY` (`ApplyForge.Gemini`) and Gmail 16-char **App Password** (`ApplyForge.Gmail`) encrypted inside **Windows Credential Manager**.
- **Google Sheets (with Automatic CSV Fallback)**: Place `credentials/google_service_account.json` (or OAuth client JSON) and set `GOOGLE_SHEET_ID` in `.env`; without Sheets credentials, ApplyForge tracks all records in `data/applied_jobs.db` and `output/applications.csv`.

---

## Running Tests

```bash
pytest -v
```
