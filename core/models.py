"""Shared Pydantic domain models for ApplyForge."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, computed_field


class PortalType(str, Enum):
    LINKEDIN = "linkedin"
    GREENHOUSE = "greenhouse"
    LEVER = "lever"
    WORKDAY = "workday"
    INDEED = "indeed"
    ASHBY = "ashby"
    SMARTRECRUITERS = "smartrecruiters"
    WORKABLE = "workable"
    BAMBOOHR = "bamboohr"
    REMOTEOK = "remoteok"
    REMOTIVE = "remotive"
    WEWORKREMOTELY = "weworkremotely"
    WELLFOUND = "wellfound"
    GLASSDOOR = "glassdoor"
    WORKINGNOMADS = "workingnomads"
    CAREERS_PAGE = "careers_page"
    XING = "xing"
    SNAPHUNT = "snaphunt"
    TURING = "turing"
    MICRO1 = "micro1"
    # Open / Tech ATS platforms
    TEAMTAILOR = "teamtailor"
    RECRUITEE = "recruitee"
    PINPOINT = "pinpoint"
    COMEET = "comeet"
    RIPPLING = "rippling"
    DOVER = "dover"
    JAZZHR = "jazzhr"
    ZOHORECRUIT = "zoho_recruit"
    GEM = "gem"
    # Enterprise ATS & Major Boards
    ORACLECLOUD = "oraclecloud"
    ICIMS = "icims"
    TALEO = "taleo"
    EIGHTFOLD = "eightfold"
    PHENOM = "phenom"
    DARWINBOX = "darwinbox"
    NAUKRI = "naukri"
    INSTAHYRE = "instahyre"
    AMAZON_JOBS = "amazon_jobs"
    GENERIC = "generic"


class ApplicationStatus(str, Enum):
    DISCOVERED = "DISCOVERED"
    FILTERED_OUT = "FILTERED_OUT"
    TAILORED = "TAILORED"
    READY_FOR_REVIEW = "READY_FOR_REVIEW"
    SUBMITTED = "SUBMITTED"
    SKIPPED = "SKIPPED"
    FAILED = "FAILED"


class JobPosting(BaseModel):
    """Normalized representation of a discovered job posting."""

    url: str
    title: str
    company: str
    location: str = "Remote"
    description: str = ""
    portal: PortalType = PortalType.GENERIC
    requisition_id: str | None = None
    salary_min: int | None = None
    salary_max: int | None = None
    posted_at: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @computed_field
    @property
    def normalized_url(self) -> str:
        """Canonicalized URL without tracking fragments/query noise."""
        clean = self.url.strip().split("#")[0]
        if "?" in clean and self.portal in {PortalType.LINKEDIN, PortalType.INDEED}:
            base, query = clean.split("?", 1)
            kept = [
                part
                for part in query.split("&")
                if part.startswith(("jk=", "currentJobId=", "gh_jid="))
            ]
            clean = f"{base}?{'&'.join(kept)}" if kept else base
        return clean.rstrip("/")

    @computed_field
    @property
    def company_role_hash(self) -> str:
        """Deterministic SHA-256 prefix for deduplicating company + role pairs."""
        key = f"{self.company.strip().lower()}::{self.title.strip().lower()}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


class RelevanceResult(BaseModel):
    """Output of the two-stage relevance gate."""

    passed_rules: bool
    rule_reasons: list[str] = Field(default_factory=list)
    llm_score: float = 0.0
    llm_reasoning: str = ""
    accepted: bool = False
    match_percent: int = 0
    match_reasons: list[str] = Field(default_factory=list)


class CanonicalBullet(BaseModel):
    id: str
    text: str
    metrics: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)


class CanonicalExperience(BaseModel):
    id: str
    company: str
    title: str
    location: str = ""
    start_date: str
    end_date: str
    domain: str = ""
    bullets: list[CanonicalBullet] = Field(default_factory=list)


class CanonicalEducation(BaseModel):
    institution: str
    degree: str
    graduation_year: str
    location: str = ""
    gpa: str = ""


class CanonicalCertification(BaseModel):
    name: str
    issuer: str
    year: str


_JOB_AUTOMATION_PROJECT_TERMS: tuple[str, ...] = (
    "applyforge",
    "job application agent",
    "job-application agent",
    "job seeking agent",
    "job-seeking agent",
    "auto-fills portals",
    "auto-fill portals",
    "autofill portals",
    "scores ats",
)


class CanonicalProject(BaseModel):
    name: str
    summary: str
    tools: list[str] = Field(default_factory=list)
    url: str = ""
    exclude_from_applications: bool = False

    def is_application_automation(self) -> bool:
        """Return True when the project is a job-application automation tool (opsec risk)."""
        if self.exclude_from_applications:
            return True
        hay = f"{self.name} {self.summary} {self.url}".lower()
        return any(term in hay for term in _JOB_AUTOMATION_PROJECT_TERMS)


class CanonicalResume(BaseModel):
    """Immutable verified candidate profile loaded from profile/canonical_resume.yaml."""

    schema_version: str = "1.0"
    personal: dict[str, Any]
    links: dict[str, str] = Field(default_factory=dict)
    summary: dict[str, Any]
    experience: list[CanonicalExperience] = Field(default_factory=list)
    education: list[CanonicalEducation] = Field(default_factory=list)
    certifications: list[CanonicalCertification] = Field(default_factory=list)
    skills: dict[str, list[str]] = Field(default_factory=dict)
    projects: list[CanonicalProject] = Field(default_factory=list)
    screening_defaults: dict[str, Any] = Field(default_factory=dict)

    def application_safe_projects(self) -> list[CanonicalProject]:
        """Return verified projects safe to highlight in job outreach and tailored resumes."""
        safe = [proj for proj in self.projects if not proj.is_application_automation()]
        return safe if safe else list(self.projects)

    def all_canonical_skills(self) -> list[str]:
        """Return deduplicated list of all verified skills and bullet tools."""
        seen: dict[str, str] = {}
        for group in self.skills.values():
            for item in group:
                seen.setdefault(item.lower(), item)
        for exp in self.experience:
            for bullet in exp.bullets:
                for tool in bullet.tools:
                    seen.setdefault(tool.lower(), tool)
        for proj in self.projects:
            for tool in proj.tools:
                seen.setdefault(tool.lower(), tool)
        return list(seen.values())


class TailoredExperienceItem(BaseModel):
    id: str
    company: str
    title: str
    location: str = ""
    start_date: str
    end_date: str
    bullets: list[str] = Field(default_factory=list)


class TailoredResume(BaseModel):
    """Structured output produced by LLM tailoring and verified by FactVerifier."""

    headline: str
    summary: str
    skills_highlighted: dict[str, list[str]] = Field(default_factory=dict)
    experience: list[TailoredExperienceItem] = Field(default_factory=list)
    education: list[CanonicalEducation] = Field(default_factory=list)
    certifications: list[CanonicalCertification] = Field(default_factory=list)
    projects: list[CanonicalProject] = Field(default_factory=list)
    tailoring_notes: str = ""

    def to_plain_text(self) -> str:
        """Flatten tailored resume into plain text for ATS scoring."""
        parts = [self.headline, self.summary]
        for category, items in self.skills_highlighted.items():
            parts.append(f"{category}: {', '.join(items)}")
        for exp in self.experience:
            parts.append(f"{exp.title} at {exp.company} ({exp.start_date} - {exp.end_date})")
            parts.extend(exp.bullets)
        for edu in self.education:
            parts.append(f"{edu.degree} - {edu.institution} ({edu.graduation_year})")
        for cert in self.certifications:
            parts.append(f"{cert.name} ({cert.issuer}, {cert.year})")
        for proj in self.projects:
            parts.append(f"{proj.name}: {proj.summary} ({', '.join(proj.tools)})")
        return "\n".join(parts)


class ATSReport(BaseModel):
    """Baseline vs. tailored ATS match report."""

    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    domain_keywords: list[str] = Field(default_factory=list)
    baseline_score: float = 0.0
    tailored_score: float = 0.0
    score_delta: float = 0.0
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)


class FactCheckViolation(BaseModel):
    category: str
    severity: str = "error"
    message: str
    found: str = ""
    expected: str = ""


class FactCheckResult(BaseModel):
    passed: bool
    violations: list[FactCheckViolation] = Field(default_factory=list)

    def feedback_prompt(self) -> str:
        """Format violations as actionable retry instructions for the LLM."""
        if not self.violations:
            return ""
        lines = ["Your previous output violated the Canonical Fact Guardrail:"]
        for v in self.violations:
            lines.append(f"- [{v.category}] {v.message}")
        lines.append("Fix every violation above using ONLY facts from canonical_resume.yaml.")
        return "\n".join(lines)


class OutreachDraft(BaseModel):
    company: str
    role: str
    cold_email_subject: str
    cold_email_body: str
    linkedin_connection_note: str
    angle: str = "hiring_manager"
    humanity_score: float = 100.0
    word_count: int = 0
    humanity_flags: list[str] = Field(default_factory=list)
    file_path: str | None = None


class ApplicationRecord(BaseModel):
    """Persisted record in SQLite, Google Sheets, and CSV backup."""

    job_id: str | None = None
    url: str
    normalized_url: str
    requisition_id: str | None = None
    company_role_hash: str
    company: str
    title: str
    portal: str
    location: str = ""
    status: ApplicationStatus = ApplicationStatus.DISCOVERED
    llm_fit_score: float = 0.0
    baseline_ats_score: float = 0.0
    tailored_ats_score: float = 0.0
    pdf_path: str = ""
    outreach_path: str = ""
    screenshot_path: str = ""
    notes: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
