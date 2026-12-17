"""Two-stage relevance gate: fast rule-based filter followed by Ollama LLM fit scoring."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import re

from pydantic import BaseModel, Field

from core.config import AppConfig, FilterRules, load_app_config, load_filter_rules
from core.llm_client import ModelTier, OllamaLLMClient
from core.models import CanonicalResume, JobPosting, RelevanceResult

logger = logging.getLogger(__name__)


class _FitScoreResponse(BaseModel):
    score: float = Field(..., ge=1.0, le=10.0)
    reasoning: str


def parse_posted_age_days(posted_at: str | int | float | None, *, now: datetime | None = None) -> float | None:
    """Parse ISO, RFC 2822, Unix epoch, or relative age strings ('12 days ago') into age in days."""
    if posted_at is None or posted_at == "":
        return None
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    # Numeric epoch seconds or milliseconds
    if isinstance(posted_at, (int, float)):
        ts = float(posted_at)
        if ts > 1e12:
            ts /= 1000.0
        dt_val = datetime.fromtimestamp(ts, tz=timezone.utc)
        return max(0.0, (ref_now - dt_val).total_seconds() / 86400.0)

    raw = str(posted_at).strip()
    if not raw:
        return None
    low = raw.lower()
    if raw.isdigit():
        return parse_posted_age_days(int(raw), now=ref_now)
    if low in {"today", "just now"}:
        return 0.0
    if low == "yesterday":
        return 1.0
    rel_m = re.search(r"(\d+)\s*\+?\s*(hour|day|week|month)s?\s+ago", low)
    if rel_m:
        qty = float(rel_m.group(1))
        unit = rel_m.group(2)
        mult = {"hour": 1.0 / 24.0, "day": 1.0, "week": 7.0, "month": 30.0}[unit]
        return qty * mult

    try:
        iso_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if iso_dt.tzinfo is None:
            iso_dt = iso_dt.replace(tzinfo=timezone.utc)
        return max(0.0, (ref_now - iso_dt).total_seconds() / 86400.0)
    except Exception:
        pass

    try:
        rfc_dt = parsedate_to_datetime(raw)
        if rfc_dt.tzinfo is None:
            rfc_dt = rfc_dt.replace(tzinfo=timezone.utc)
        return max(0.0, (ref_now - rfc_dt).total_seconds() / 86400.0)
    except Exception:
        return None


def extract_yoe_bounds(text_low: str) -> tuple[int | None, int | None]:
    """Extract numeric min/max years of experience requirements from JD text."""
    range_m = re.search(r"(\d+)\s*(?:-|to|–)\s*(\d+)\s*\+?\s*years?\s+(?:of\s+)?experience", text_low)
    if range_m:
        lo, hi = int(range_m.group(1)), int(range_m.group(2))
        return (min(lo, hi), max(lo, hi))
    nums = [int(y) for y in re.findall(r"(\d+)\+?\s+years?\s+(?:of\s+)?experience", text_low)]
    if nums:
        return (min(nums), max(nums))
    return (None, None)


def classify_seniority(title_low: str, yoe_min: int | None = None) -> str:
    """Map job title and YoE hint to NextHire-style seniority bucket."""
    if any(k in title_low for k in ("director", "vp ", "vice president", "head of", "engineering manager", "manager")):
        return "management"
    if any(k in title_low for k in ("lead", "principal", "staff", "architect")):
        return "lead"
    if any(k in title_low for k in ("senior", "sr.", "sr ", "iii")):
        return "senior"
    if any(k in title_low for k in ("fresher", "intern", "trainee", "graduate")):
        return "fresher"
    if any(k in title_low for k in ("junior", "jr.", "jr ", "entry", "associate", " i")):
        return "entry"
    if yoe_min is not None:
        if yoe_min == 0:
            return "fresher"
        if yoe_min <= 2:
            return "entry"
        if yoe_min <= 4:
            return "mid"
        if yoe_min <= 7:
            return "senior"
        return "lead"
    return "mid"


def compute_match_breakdown(
    job: JobPosting,
    canonical: CanonicalResume,
    rules: FilterRules | None = None,
) -> tuple[int, list[str]]:
    """Compute a 0-100 match percentage and human-readable match_reasons breakdown."""
    reasons: list[str] = []
    hay_low = f"{job.title} {job.description}".lower()
    title_low = job.title.lower()
    skills = [s for s in canonical.all_canonical_skills() if s]
    matched_skills = [s for s in skills if s.lower() in hay_low]

    # Skill component (up to 55 pts)
    if matched_skills:
        skill_pts = min(55, 22 + len(matched_skills) * 7)
        preview = ", ".join(matched_skills[:4])
        extra = f" (+{len(matched_skills) - 4})" if len(matched_skills) > 4 else ""
        reasons.append(f"Skills ({len(matched_skills)}): {preview}{extra}")
    else:
        skill_pts = 10
        reasons.append("Low explicit skill overlap in JD")

    # Role title focus component (up to 20 pts)
    headline_words = {
        w.strip(",/()")
        for w in str(canonical.summary.get("headline", "")).lower().split()
        if len(w.strip(",/()")) > 2
    }
    title_hits = [w for w in headline_words if w in title_low]
    if rules and rules.title_whitelist:
        wl_hits = [w for w in rules.title_whitelist if w.lower() in title_low]
    else:
        wl_hits = []
    if wl_hits or title_hits:
        title_pts = 20
        reasons.append(f"Title alignment: {', '.join((wl_hits or title_hits)[:2])}")
    else:
        title_pts = 6

    # Seniority / YoE component (up to 15 pts)
    yoe_min, yoe_max = extract_yoe_bounds(hay_low)
    seniority = classify_seniority(title_low, yoe_min)
    max_yoe_cfg = rules.max_years_experience_required if rules else 10
    if yoe_max is not None and yoe_max > max_yoe_cfg:
        yoe_pts = 0
        reasons.append(f"Seniority ({seniority}): requires {yoe_max}+ yrs")
    else:
        yoe_pts = 15
        yoe_txt = f"{yoe_min or 0}-{yoe_max}+ yrs" if yoe_max is not None else "YoE flexible/unlisted"
        reasons.append(f"Level: {seniority.title()} ({yoe_txt})")

    # Location / remote / salary fit (up to 10 pts)
    loc_low = f"{job.location} {job.description}".lower()
    if "remote" in loc_low:
        loc_pts = 10
        reasons.append("Remote compatible")
    else:
        loc_pts = 6

    total = max(5, min(99, int(round(skill_pts + title_pts + yoe_pts + loc_pts))))
    return total, reasons


class RelevanceFilter:
    """Two-stage relevance pipeline: Stage 1 rules (filters.yaml) + Stage 2 LLM fit gate."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        rules: FilterRules | None = None,
        llm_client: OllamaLLMClient | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.rules = rules or load_filter_rules()
        self.llm_client = llm_client or OllamaLLMClient(self.config)

    def apply_rule_filter(self, job: JobPosting) -> tuple[bool, list[str]]:
        """Stage 1: Deterministic blacklists, whitelists, location, salary, experience rules."""
        reasons: list[str] = []
        title_low = job.title.lower()
        company_low = job.company.lower()
        jd_low = job.description.lower()
        loc_low = job.location.lower()

        # Company blacklist / whitelist
        for bad_co in self.rules.company_blacklist:
            if bad_co.lower() in company_low:
                reasons.append(f"Blacklisted company match: {bad_co}")

        if self.rules.require_company_whitelist and self.rules.company_whitelist:
            if not any(good.lower() in company_low for good in self.rules.company_whitelist):
                reasons.append("Company not in company_whitelist")

        # Title blacklist / whitelist
        for bad_title in self.rules.title_blacklist:
            if re.search(rf"\b{re.escape(bad_title.lower())}\b", title_low):
                reasons.append(f"Blacklisted title keyword: {bad_title}")

        if self.rules.title_whitelist:
            if not any(good.lower() in title_low for good in self.rules.title_whitelist):
                reasons.append("Title did not match any title_whitelist entry")

        # Dealbreaker JD keywords & user exclude_keywords
        for bad_kw in [*self.rules.keyword_blacklist, *self.rules.exclude_keywords]:
            if bad_kw and (bad_kw.lower() in jd_low or bad_kw.lower() in title_low):
                reasons.append(f"Excluded keyword match: {bad_kw}")

        # Required keyword threshold (only checked if JD has substantive text)
        if len(jd_low) > 60 and self.rules.keyword_whitelist:
            matches = sum(1 for kw in self.rules.keyword_whitelist if kw.lower() in jd_low)
            if matches < self.rules.min_keyword_matches:
                reasons.append(
                    f"Matched {matches} whitelisted JD keywords (min required: {self.rules.min_keyword_matches})"
                )

        # Job type / work-mode & location rules (all | remote_only | hybrid | onsite)
        job_type = self.rules.effective_job_type
        is_remote_role = any(
            tok in loc_low or tok in jd_low
            for tok in ("remote", "work from home", "wfh", "telecommute", "anywhere")
        )
        is_hybrid_role = "hybrid" in loc_low or "hybrid" in jd_low
        is_remote_locked = (
            "remote" in loc_low
            or any(tok in jd_low for tok in ("remote only", "100% remote", "fully remote"))
        )

        if job_type == "remote_only":
            if not is_remote_role:
                reasons.append("Role does not indicate Remote availability")
        else:
            if job_type == "hybrid" and not is_hybrid_role:
                reasons.append(f"Role ('{job.location}') does not indicate Hybrid arrangement")
            elif job_type == "onsite" and is_remote_locked:
                reasons.append(f"Role ('{job.location}') is Remote; job_type_filter is set to On-site")
            if self.rules.locations_allowed:
                if not any(loc.lower() in loc_low or loc.lower() in jd_low for loc in self.rules.locations_allowed):
                    reasons.append(f"Location '{job.location}' not in locations_allowed")

        # Date posted recency filter (0 = anytime)
        if self.rules.date_posted_max_days > 0:
            age_days = parse_posted_age_days(job.posted_at)
            if age_days is not None and age_days > float(self.rules.date_posted_max_days):
                reasons.append(
                    f"Posted {int(age_days)}d ago (older than {self.rules.date_posted_max_days}d limit)"
                )

        # Optional parsed salary floor & unlisted-salary toggle
        if self.rules.min_salary_usd > 0:
            if job.salary_max is None:
                if not self.rules.include_unlisted_salary:
                    reasons.append("Salary unlisted (include_unlisted_salary is disabled)")
            elif job.salary_max < self.rules.min_salary_usd:
                reasons.append(
                    f"Max salary {job.salary_max} below floor {self.rules.min_salary_usd}"
                )

        # Years of experience ceiling check, unlisted-YoE toggle & seniority filter
        yoe_min, yoe_max = extract_yoe_bounds(jd_low)
        if yoe_max is not None:
            if yoe_max > self.rules.max_years_experience_required:
                reasons.append(
                    f"Requires {yoe_max}+ years experience (max configured: {self.rules.max_years_experience_required})"
                )
        elif not self.rules.include_unlisted_experience:
            reasons.append("Years of experience unlisted (include_unlisted_experience is disabled)")

        if self.rules.experience_levels:
            allowed_lvls = {lvl.strip().lower() for lvl in self.rules.experience_levels if lvl.strip()}
            detected_lvl = classify_seniority(title_low, yoe_min)
            if allowed_lvls and detected_lvl not in allowed_lvls:
                reasons.append(f"Experience level '{detected_lvl}' not in selected levels ({', '.join(sorted(allowed_lvls))})")

        return (len(reasons) == 0, reasons)

    def evaluate(
        self,
        *,
        job: JobPosting,
        canonical: CanonicalResume,
        use_llm: bool = True,
    ) -> RelevanceResult:
        """Run Stage 1 rules and Stage 2 LLM fit-scoring (1-10) with match breakdown."""
        match_pct, match_reasons = compute_match_breakdown(job, canonical, self.rules)
        passed_rules, rule_reasons = self.apply_rule_filter(job)
        if not passed_rules:
            return RelevanceResult(
                passed_rules=False,
                rule_reasons=rule_reasons,
                llm_score=0.0,
                llm_reasoning="Rejected during Stage 1 rule filtering.",
                accepted=False,
                match_percent=match_pct,
                match_reasons=match_reasons,
            )

        if not use_llm:
            return RelevanceResult(
                passed_rules=True,
                rule_reasons=[],
                llm_score=8.0,
                llm_reasoning="LLM scoring bypassed; accepted by Stage 1 rules.",
                accepted=True,
                match_percent=match_pct,
                match_reasons=match_reasons,
            )

        system_prompt = (
            "You are a technical career advisor evaluating job-candidate fit on a 1.0 to 10.0 scale.\n"
            "Score strictly on genuine overlap in skills, seniority, and domain. Provide concise reasoning."
        )
        user_prompt = (
            f"Candidate Headline: {canonical.summary.get('headline')}\n"
            f"Candidate Summary: {canonical.summary.get('base_summary')}\n"
            f"Candidate Skills: {canonical.all_canonical_skills()}\n\n"
            f"Job Title: {job.title}\n"
            f"Company: {job.company}\n"
            f"Location: {job.location}\n"
            f"Description:\n{job.description[:4000]}"
        )

        try:
            res = self.llm_client.generate_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_model=_FitScoreResponse,
                tier=ModelTier.FAST,
            )
            accepted = res.score >= self.config.scoring.min_llm_fit_score
            blended_pct = max(5, min(99, int(round(0.45 * match_pct + 0.55 * (res.score * 10.0)))))
            return RelevanceResult(
                passed_rules=True,
                rule_reasons=[],
                llm_score=round(res.score, 2),
                llm_reasoning=res.reasoning,
                accepted=accepted,
                match_percent=blended_pct,
                match_reasons=[*match_reasons, f"LLM fit: {round(res.score, 1)}/10"],
            )
        except Exception as exc:
            logger.warning("Stage 2 LLM fit scoring failed (%s); falling back to keyword heuristic.", exc)
            kw_overlap = sum(
                1 for s in canonical.all_canonical_skills() if s.lower() in job.description.lower()
            )
            heuristic = min(10.0, 5.0 + kw_overlap * 0.7)
            return RelevanceResult(
                passed_rules=True,
                rule_reasons=[],
                llm_score=round(heuristic, 2),
                llm_reasoning=f"Fallback heuristic based on {kw_overlap} skill overlaps.",
                accepted=heuristic >= self.config.scoring.min_llm_fit_score,
                match_percent=match_pct,
                match_reasons=match_reasons,
            )
