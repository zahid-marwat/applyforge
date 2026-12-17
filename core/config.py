"""Configuration loader merging .env, config/settings.yaml, config/filters.yaml, and canonical resume."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from core.models import CanonicalResume

ROOT_DIR = Path(__file__).resolve().parent.parent


def resolve_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT_DIR / path).resolve()


class FilterRules(BaseModel):
    title_whitelist: list[str] = Field(default_factory=list)
    title_blacklist: list[str] = Field(default_factory=list)
    company_blacklist: list[str] = Field(default_factory=list)
    require_company_whitelist: bool = False
    company_whitelist: list[str] = Field(default_factory=list)
    keyword_whitelist: list[str] = Field(default_factory=list)
    min_keyword_matches: int = 1
    keyword_blacklist: list[str] = Field(default_factory=list)
    locations_allowed: list[str] = Field(default_factory=list)
    remote_only: bool = False
    job_type_filter: str = "all"  # Options: all | remote_only | hybrid | onsite
    experience_levels: list[str] = Field(default_factory=list)  # fresher|entry|mid|senior|lead|management
    date_posted_max_days: int = 0  # 0=anytime, 1=24h, 7=week, 30=month
    exclude_keywords: list[str] = Field(default_factory=list)
    include_unlisted_experience: bool = True
    include_unlisted_salary: bool = True
    min_salary_usd: int = 0
    max_years_experience_required: int = 20

    @property
    def effective_job_type(self) -> str:
        """Return canonical job type mode ('all', 'remote_only', 'hybrid', or 'onsite')."""
        raw = (self.job_type_filter or "all").strip().lower()
        if self.remote_only or raw == "remote_only":
            return "remote_only"
        if raw in {"hybrid", "onsite", "all"}:
            return raw
        return "all"


class TierConfig(BaseModel):
    provider: str = "local_qwen4"
    model: str = "qwen4:35b-a3b"
    fallback_provider: str = "gemini"
    fallback_model: str = "gemini-3.5-flash-lite"


class LLMSettings(BaseModel):
    routing_mode: str = "hybrid"
    temperature_fast: float = 0.1
    temperature_precision: float = 0.2
    max_retries: int = 3
    timeout_seconds: int = 90
    fast_tier: TierConfig = Field(default_factory=TierConfig)
    precision_tier: TierConfig = Field(
        default_factory=lambda: TierConfig(
            provider="gemini",
            model="gemini-3.8-flash",
            fallback_provider="local_qwen4",
            fallback_model="qwen4:35b-a3b",
        )
    )


class DiscoverySettings(BaseModel):
    poll_interval_minutes: int = 60
    max_jobs_per_scan: int = 50
    enabled_sources: list[str] = Field(default_factory=list)
    greenhouse_boards: list[str] = Field(default_factory=list)
    lever_companies: list[str] = Field(default_factory=list)
    ashby_boards: list[str] = Field(default_factory=list)
    smartrecruiters_companies: list[str] = Field(default_factory=list)
    workable_accounts: list[str] = Field(default_factory=list)
    bamboohr_subdomains: list[str] = Field(default_factory=list)
    workday_tenants: list[dict[str, str]] = Field(default_factory=list)
    linkedin_search_urls: list[str] = Field(default_factory=list)
    indeed_rss_queries: list[dict[str, str]] = Field(default_factory=list)
    remoteok_tags: list[str] = Field(default_factory=list)
    remotive_queries: list[str] = Field(default_factory=list)
    weworkremotely_feeds: list[str] = Field(default_factory=list)
    workingnomads_keywords: list[str] = Field(default_factory=list)
    manatal_careers_pages: list[str] = Field(default_factory=list)
    teamtailor_sites: list[str] = Field(default_factory=list)
    recruitee_companies: list[str] = Field(default_factory=list)
    pinpoint_companies: list[str] = Field(default_factory=list)
    comeet_boards: list[Any] = Field(default_factory=list)
    rippling_boards: list[str] = Field(default_factory=list)
    dover_companies: list[str] = Field(default_factory=list)
    jazzhr_companies: list[str] = Field(default_factory=list)
    zoho_recruit_urls: list[str] = Field(default_factory=list)
    gem_companies: list[str] = Field(default_factory=list)


class ScoringSettings(BaseModel):
    min_llm_fit_score: float = 7.0
    max_tailor_retries: int = 3
    target_ats_score: float = 78.0
    strict_fact_verification: bool = True


class AutomationSettings(BaseModel):
    execution_mode: str = "review-each"
    max_daily_applications: int = 15
    auto_submit_min_ats_score: float = 85.0
    auto_submit_whitelisted_portals: list[str] = Field(default_factory=lambda: ["greenhouse", "lever"])
    min_action_delay_sec: float = 1.2
    max_action_delay_sec: float = 3.8
    min_typing_delay_ms: int = 35
    max_typing_delay_ms: int = 110
    page_load_timeout_ms: int = 45000
    screenshot_before_submit: bool = True
    use_stealth: bool = True


class TrackingSettings(BaseModel):
    enable_google_sheets: bool = True
    worksheet_name: str = "Applications"
    always_write_csv_backup: bool = True


class OutreachEmailSettings(BaseModel):
    max_daily_emails: int = 10
    max_hourly_emails: int = 3
    min_cooldown_seconds: int = 180
    duplicate_recipient_cooldown_days: int = 14
    max_links_allowed: int = 2
    block_identical_body_reuse: bool = True
    verify_recipient_domain: bool = True


class LinkedInSafetySettings(BaseModel):
    """Anti-bot velocity, behavior, and note-uniqueness guardrails for LinkedIn."""

    max_daily_connections: int = 8
    max_weekly_connections: int = 35
    max_hourly_connections: int = 3
    min_cooldown_seconds: int = 300
    max_cooldown_jitter_seconds: int = 240
    duplicate_profile_cooldown_days: int = 30
    max_note_chars: int = 200
    enforce_active_hours: bool = True
    active_hour_start: int = 8
    active_hour_end: int = 21
    min_profile_dwell_sec: float = 5.5
    max_profile_dwell_sec: float = 12.5
    block_identical_note_reuse: bool = True
    review_before_send: bool = True


class ApplyStrategySettings(BaseModel):
    """User-selectable delivery channels when running Apply / Start Apply on listed jobs."""

    cold_email: bool = True
    cold_email_auto_send: bool = False
    portal_fill: bool = False
    linkedin_connect: bool = False
    linkedin_message: bool = False


class RemoteAccessSettings(BaseModel):
    """Secure TLS HTTPS + WSS mobile remote control settings."""

    enabled: bool = True
    bind_host: str = "0.0.0.0"
    port: int = 8765
    use_tls: bool = True
    require_token_on_localhost: bool = False
    cert_file: str = "data/certs/applyforge.crt"
    key_file: str = "data/certs/applyforge.key"
    auth_state_file: str = "data/remote_auth.json"
    session_ttl_hours: int = 24


class PathsSettings(BaseModel):
    canonical_resume: str = "profile/canonical_resume.yaml"
    filters_config: str = "config/filters.yaml"
    database: str = "data/applied_jobs.db"
    url_queue: str = "data/url_queue.json"
    resume_template: str = "templates/resume_ats.html.j2"
    resumes_output_dir: str = "output/resumes"
    outreach_output_dir: str = "output/outreach"
    screenshots_dir: str = "output/screenshots"
    csv_fallback_path: str = "output/applications.csv"
    models_dir: str = "models/qwen4"
    accounts_metadata: str = "credentials/accounts.json"


class EnvConfig(BaseModel):
    """Runtime environment variables loaded from .env."""

    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen4:35b-a3b"

    routing_mode: str = "hybrid"
    local_llm_backend: str = "ollama"
    local_model_path: str = "./models/qwen4"
    local_llm_base_url: str = "http://127.0.0.1:11434/v1"
    local_llm_api_key: str = "ollama"
    local_llm_model: str = "qwen4:35b-a3b"
    ollama_bin_path: str = "ollama"
    ollama_port: int = 11434
    ollama_auto_start: bool = True

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model: str = "gemini-3.8-flash"
    gemini_fast_model: str = "gemini-3.5-flash-lite"

    chrome_user_data_dir: str = "./data/chrome_profile"
    chrome_channel: str = "chrome"
    headless: bool = False

    execution_mode: str = "review-each"
    max_daily_applications: int = 15
    min_auto_submit_ats_score: float = 85.0

    google_auth_mode: str = "service_account"
    google_service_account_file: str = "./credentials/google_service_account.json"
    google_oauth_client_file: str = "./credentials/google_oauth_client.json"
    google_oauth_token_file: str = "./credentials/google_oauth_token.json"
    google_sheet_id: str = ""
    google_sheet_worksheet: str = "Applications"

    log_level: str = "INFO"


class AppConfig(BaseModel):
    profile_id: str = "default"
    app: dict[str, Any] = Field(default_factory=dict)
    paths: PathsSettings = Field(default_factory=PathsSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    discovery: DiscoverySettings = Field(default_factory=DiscoverySettings)
    scoring: ScoringSettings = Field(default_factory=ScoringSettings)
    automation: AutomationSettings = Field(default_factory=AutomationSettings)
    tracking: TrackingSettings = Field(default_factory=TrackingSettings)
    outreach_email: OutreachEmailSettings = Field(default_factory=OutreachEmailSettings)
    linkedin_safety: LinkedInSafetySettings = Field(default_factory=LinkedInSafetySettings)
    apply_strategy: ApplyStrategySettings = Field(default_factory=ApplyStrategySettings)
    remote_access: RemoteAccessSettings = Field(default_factory=RemoteAccessSettings)
    env: EnvConfig = Field(default_factory=EnvConfig)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping.")
    return data


def _read_gemini_key_from_vault(profile_id: str = "default") -> str:
    service = "ApplyForge.Gemini" if profile_id == "default" else f"ApplyForge.{profile_id}.Gemini"
    if profile_id == "default":
        env_key = os.getenv("GEMINI_API_KEY", "").strip()
        if env_key and "your-gemini-api-key" not in env_key.lower():
            return env_key
    try:
        import keyring

        secret = keyring.get_password(service, "default")
        if secret:
            return secret.strip()
    except Exception:
        pass
    return ""


def _load_env_config(profile_id: str = "default") -> EnvConfig:
    load_dotenv(ROOT_DIR / ".env", override=False)
    return EnvConfig(
        llm_base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
        llm_api_key=os.getenv("LLM_API_KEY", "ollama"),
        llm_model=os.getenv("LLM_MODEL", "qwen4:35b-a3b"),
        routing_mode=os.getenv("ROUTING_MODE", "hybrid"),
        local_llm_backend=os.getenv("LOCAL_LLM_BACKEND", "ollama"),
        local_model_path=os.getenv("LOCAL_MODEL_PATH", "./models/qwen4"),
        local_llm_base_url=os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
        local_llm_api_key=os.getenv("LOCAL_LLM_API_KEY", "ollama"),
        local_llm_model=os.getenv("LOCAL_LLM_MODEL", "qwen4:35b-a3b"),
        ollama_bin_path=os.getenv("OLLAMA_BIN_PATH", "ollama"),
        ollama_port=int(os.getenv("OLLAMA_PORT", "11434")),
        ollama_auto_start=os.getenv("OLLAMA_AUTO_START", "true").lower() in {"1", "true", "yes"},
        gemini_api_key=_read_gemini_key_from_vault(profile_id),
        gemini_base_url=os.getenv(
            "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
        ),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        gemini_fast_model=os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"),
        chrome_user_data_dir=os.getenv("CHROME_USER_DATA_DIR", "./data/chrome_profile"),
        chrome_channel=os.getenv("CHROME_CHANNEL", "chrome"),
        headless=os.getenv("HEADLESS", "false").lower() in {"1", "true", "yes"},
        execution_mode=os.getenv("EXECUTION_MODE", "review-each"),
        max_daily_applications=int(os.getenv("MAX_DAILY_APPLICATIONS", "15")),
        min_auto_submit_ats_score=float(os.getenv("MIN_AUTO_SUBMIT_ATS_SCORE", "85.0")),
        google_auth_mode=os.getenv("GOOGLE_AUTH_MODE", "service_account"),
        google_service_account_file=os.getenv(
            "GOOGLE_SERVICE_ACCOUNT_FILE", "./credentials/google_service_account.json"
        ),
        google_oauth_client_file=os.getenv(
            "GOOGLE_OAUTH_CLIENT_FILE", "./credentials/google_oauth_client.json"
        ),
        google_oauth_token_file=os.getenv(
            "GOOGLE_OAUTH_TOKEN_FILE", "./credentials/google_oauth_token.json"
        ),
        google_sheet_id=os.getenv("GOOGLE_SHEET_ID", ""),
        google_sheet_worksheet=os.getenv("GOOGLE_SHEET_WORKSHEET", "Applications"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


@lru_cache(maxsize=1)
def load_app_config(
    settings_path: str | Path | None = None,
    profile_id: str | None = None,
) -> AppConfig:
    """Load merged application settings from active profile's YAML + environment variables."""
    from core.profiles import ProfileManager

    pm = ProfileManager()
    active_id = pm.get_active_profile_id(override=profile_id)
    prof_paths = pm.get_profile_paths(active_id)

    target = resolve_path(settings_path) if settings_path else prof_paths["settings_config"]
    raw = _read_yaml(target)
    env_cfg = _load_env_config(profile_id=active_id)
    cfg = AppConfig(profile_id=active_id, **raw, env=env_cfg)

    # Guarantee profile isolation on all mutable data, credential, browser, and output paths
    if settings_path is None:
        cfg.paths.canonical_resume = str(prof_paths["canonical_resume"])
        cfg.paths.filters_config = str(prof_paths["filters_config"])
        cfg.paths.database = str(prof_paths["database"])
        cfg.paths.url_queue = str(prof_paths["url_queue"])
        cfg.paths.resumes_output_dir = str(prof_paths["resumes_output_dir"])
        cfg.paths.outreach_output_dir = str(prof_paths["outreach_output_dir"])
        cfg.paths.screenshots_dir = str(prof_paths["screenshots_dir"])
        cfg.paths.csv_fallback_path = str(prof_paths["csv_fallback_path"])
        cfg.paths.accounts_metadata = str(prof_paths["accounts_metadata"])
        cfg.env.chrome_user_data_dir = str(prof_paths["chrome_profile"])
        if active_id != "default":
            cfg.env.google_service_account_file = str(prof_paths["google_service_account"])
            cfg.env.google_oauth_client_file = str(prof_paths["google_oauth_client"])
            cfg.env.google_oauth_token_file = str(prof_paths["google_oauth_token"])

    # Only apply .env runtime overrides for the default profile so custom profiles keep independent toggles
    if active_id == "default":
        if os.getenv("ROUTING_MODE"):
            cfg.llm.routing_mode = env_cfg.routing_mode
        if os.getenv("EXECUTION_MODE"):
            cfg.automation.execution_mode = env_cfg.execution_mode
        if os.getenv("MAX_DAILY_APPLICATIONS"):
            cfg.automation.max_daily_applications = env_cfg.max_daily_applications
        if os.getenv("MIN_AUTO_SUBMIT_ATS_SCORE"):
            cfg.automation.auto_submit_min_ats_score = env_cfg.min_auto_submit_ats_score
        if os.getenv("GOOGLE_SHEET_WORKSHEET"):
            cfg.tracking.worksheet_name = env_cfg.google_sheet_worksheet
    return cfg


def load_filter_rules(filters_path: str | Path | None = None) -> FilterRules:
    cfg = load_app_config()
    target = resolve_path(filters_path or cfg.paths.filters_config)
    return FilterRules(**_read_yaml(target))


def load_canonical_resume(resume_path: str | Path | None = None) -> CanonicalResume:
    cfg = load_app_config()
    target = resolve_path(resume_path or cfg.paths.canonical_resume)
    return CanonicalResume(**_read_yaml(target))
