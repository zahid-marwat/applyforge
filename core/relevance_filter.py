"""Two-stage relevance gate: fast rule-based filter followed by Strata LLM fit scoring."""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field

from core.config import AppConfig, FilterRules, load_app_config, load_filter_rules
from core.llm_client import ModelTier, StrataLLMClient
from core.models import CanonicalResume, JobPosting, RelevanceResult

logger = logging.getLogger(__name__)


class _FitScoreResponse(BaseModel):
    score: float = Field(..., ge=1.0, le=10.0)
    reasoning: str


class RelevanceFilter:
    """Two-stage relevance pipeline: Stage 1 rules (filters.yaml) + Stage 2 LLM fit gate."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        rules: FilterRules | None = None,
        llm_client: StrataLLMClient | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.rules = rules or load_filter_rules()
        self.llm_client = llm_client or StrataLLMClient(self.config)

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

        # Dealbreaker JD keywords
        for bad_kw in self.rules.keyword_blacklist:
            if bad_kw.lower() in jd_low:
                reasons.append(f"Blacklisted JD keyword: {bad_kw}")

        # Required keyword threshold (only checked if JD has substantive text)
        if len(jd_low) > 60 and self.rules.keyword_whitelist:
            matches = sum(1 for kw in self.rules.keyword_whitelist if kw.lower() in jd_low)
            if matches < self.rules.min_keyword_matches:
                reasons.append(
                    f"Matched {matches} whitelisted JD keywords (min required: {self.rules.min_keyword_matches})"
                )

        # Location / remote rules
        if self.rules.remote_only and "remote" not in loc_low and "remote" not in jd_low:
            reasons.append("Role does not indicate Remote availability")
        elif self.rules.locations_allowed:
            if not any(loc.lower() in loc_low or loc.lower() in jd_low for loc in self.rules.locations_allowed):
                reasons.append(f"Location '{job.location}' not in locations_allowed")

        # Optional parsed salary floor
        if self.rules.min_salary_usd > 0 and job.salary_max is not None:
            if job.salary_max < self.rules.min_salary_usd:
                reasons.append(
                    f"Max salary {job.salary_max} below floor {self.rules.min_salary_usd}"
                )

        # Years of experience ceiling check
        exp_matches = re.findall(r"(\d+)\+?\s+years?\s+of\s+experience", jd_low)
        if exp_matches:
            max_req = max(int(y) for y in exp_matches)
            if max_req > self.rules.max_years_experience_required:
                reasons.append(
                    f"Requires {max_req}+ years experience (max configured: {self.rules.max_years_experience_required})"
                )

        return (len(reasons) == 0, reasons)

    def evaluate(
        self,
        *,
        job: JobPosting,
        canonical: CanonicalResume,
        use_llm: bool = True,
    ) -> RelevanceResult:
        """Run Stage 1 rules and Stage 2 LLM fit-scoring (1-10)."""
        passed_rules, rule_reasons = self.apply_rule_filter(job)
        if not passed_rules:
            return RelevanceResult(
                passed_rules=False,
                rule_reasons=rule_reasons,
                llm_score=0.0,
                llm_reasoning="Rejected during Stage 1 rule filtering.",
                accepted=False,
            )

        if not use_llm:
            return RelevanceResult(
                passed_rules=True,
                rule_reasons=[],
                llm_score=8.0,
                llm_reasoning="LLM scoring bypassed; accepted by Stage 1 rules.",
                accepted=True,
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
            return RelevanceResult(
                passed_rules=True,
                rule_reasons=[],
                llm_score=round(res.score, 2),
                llm_reasoning=res.reasoning,
                accepted=accepted,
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
            )
