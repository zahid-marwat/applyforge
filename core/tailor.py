"""Hallucination-free resume tailoring pipeline combining ATSScorer, OllamaLLMClient, and FactVerifier."""

from __future__ import annotations

import logging
from typing import Any

from core.ats_scorer import ATSScorer
from core.config import AppConfig, load_app_config
from core.fact_verifier import FactVerifier
from core.llm_client import ModelTier, OllamaLLMClient
from core.models import (
    ATSReport,
    CanonicalResume,
    FactCheckResult,
    JobPosting,
    TailoredExperienceItem,
    TailoredResume,
)

logger = logging.getLogger(__name__)


class ResumeTailor:
    """Tailors a CanonicalResume for a specific JobPosting under strict FactVerifier enforcement."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        llm_client: OllamaLLMClient | None = None,
        ats_scorer: ATSScorer | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.llm_client = llm_client or OllamaLLMClient(self.config)
        self.ats_scorer = ats_scorer or ATSScorer(self.llm_client)

    def tailor_resume(
        self,
        *,
        job: JobPosting,
        canonical: CanonicalResume,
    ) -> tuple[TailoredResume, ATSReport, FactCheckResult]:
        """
        Generate a tailored resume, run FactVerifier, and retry with violation feedback
        up to `scoring.max_tailor_retries` if any guardrail check fails.
        """
        verifier = FactVerifier(canonical)
        baseline_report = self.ats_scorer.evaluate(
            jd_text=job.description,
            canonical=canonical,
            tailored=None,
            use_llm_extraction=True,
        )

        system_prompt = (
            "You are an expert technical resume architect operating under a STRICT CANONICAL FACT GUARDRAIL.\n"
            "Rules:\n"
            "1. You may ONLY rephrase the summary, reorder/reframe existing bullets, and select relevant skills "
            "from the provided canonical_resume JSON.\n"
            "2. NEVER alter company names, job titles, start_date, end_date, education, or certifications.\n"
            "3. NEVER invent new metrics, percentages, dollar figures, counts, or tools/skills absent from canonical_resume.\n"
            "4. Preserve exact numeric metrics from canonical bullets when reframing.\n"
            "5. Select the 3-4 most relevant projects verbatim from canonical_resume.projects.\n"
            "6. Incorporate missing JD keywords ONLY where truthfully supported by the candidate's canonical facts.\n"
            f"7. Tone: {canonical.summary.get('voice_guidelines', {}).get('tone', 'Direct, metric-driven, pragmatic')}."
        )

        safe_canonical = canonical.model_copy(
            update={"projects": canonical.application_safe_projects()}
        )
        canonical_json = safe_canonical.model_dump_json(indent=2)
        base_user_prompt = (
            f"Target Role: {job.title} at {job.company} ({job.location})\n"
            f"Extracted JD Required Skills: {baseline_report.required_skills}\n"
            f"Extracted JD Preferred Skills: {baseline_report.preferred_skills}\n"
            f"Extracted JD Domain Keywords: {baseline_report.domain_keywords}\n"
            f"Missing Keywords on Baseline Resume: {baseline_report.missing_keywords}\n\n"
            f"Job Description:\n{job.description[:5000]}\n\n"
            f"Canonical Resume (SOURCE OF TRUTH):\n{canonical_json}\n"
        )

        max_attempts = max(1, self.config.scoring.max_tailor_retries)
        prompt = base_user_prompt
        last_tailored: TailoredResume | None = None
        last_check = FactCheckResult(passed=False)

        for attempt in range(1, max_attempts + 1):
            escalate = attempt > 1
            try:
                tailored = self.llm_client.generate_json(
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    schema_model=TailoredResume,
                    tier=ModelTier.PRECISION,
                    force_cloud=escalate,
                )
            except Exception as exc:
                logger.warning(
                    "LLM tailoring unavailable/failed on attempt %d/%d (%s); "
                    "falling back to deterministic canonical ordering.",
                    attempt,
                    max_attempts,
                    exc,
                )
                break
            # Lock immutable education & certifications directly to canonical objects
            tailored.education = list(canonical.education)
            tailored.certifications = list(canonical.certifications)

            check = verifier.verify(tailored)
            last_tailored = tailored
            last_check = check
            if check.passed:
                final_report = self.ats_scorer.evaluate(
                    jd_text=job.description,
                    canonical=canonical,
                    tailored=tailored,
                    use_llm_extraction=False,
                )
                return tailored, final_report, check

            logger.warning(
                "FactVerifier rejected tailoring attempt %d/%d for %s (%s): %d violation(s)",
                attempt,
                max_attempts,
                job.title,
                job.company,
                len(check.violations),
            )
            prompt = f"{base_user_prompt}\n\n{check.feedback_prompt()}"

        if not self.config.scoring.strict_fact_verification and last_tailored is not None:
            final_report = self.ats_scorer.evaluate(
                jd_text=job.description,
                canonical=canonical,
                tailored=last_tailored,
                use_llm_extraction=False,
            )
            return last_tailored, final_report, last_check

        # Deterministic safe fallback: exact canonical resume ordered by JD keyword overlap
        logger.warning(
            "Falling back to deterministic canonical bullet ordering after %d failed verification attempts.",
            max_attempts,
        )
        safe_tailored = self.build_deterministic_tailored(canonical, baseline_report.required_skills)
        safe_check = verifier.verify(safe_tailored)
        safe_report = self.ats_scorer.evaluate(
            jd_text=job.description,
            canonical=canonical,
            tailored=safe_tailored,
            use_llm_extraction=False,
        )
        return safe_tailored, safe_report, safe_check

    @staticmethod
    def build_deterministic_tailored(
        canonical: CanonicalResume, priority_keywords: list[str]
    ) -> TailoredResume:
        """Zero-hallucination deterministic ordering of canonical bullets & skills."""
        kw_lower = [k.lower() for k in priority_keywords]

        def score_text(text: str) -> int:
            low = text.lower()
            return sum(1 for k in kw_lower if k in low)

        exp_items: list[TailoredExperienceItem] = []
        for exp in canonical.experience:
            ordered_bullets = sorted(
                exp.bullets,
                key=lambda b: score_text(f"{b.text} {' '.join(b.tools)}"),
                reverse=True,
            )
            exp_items.append(
                TailoredExperienceItem(
                    id=exp.id,
                    company=exp.company,
                    title=exp.title,
                    location=exp.location,
                    start_date=exp.start_date,
                    end_date=exp.end_date,
                    bullets=[b.text for b in ordered_bullets],
                )
            )

        skills_highlighted: dict[str, list[str]] = {}
        for cat, items in canonical.skills.items():
            skills_highlighted[cat] = sorted(
                items, key=lambda s: (0 if s.lower() in kw_lower else 1, s)
            )

        selected_projects = sorted(
            canonical.application_safe_projects(),
            key=lambda p: score_text(f"{p.name} {p.summary} {' '.join(p.tools)}"),
            reverse=True,
        )[:4]

        return TailoredResume(
            headline=str(canonical.summary.get("headline", "")),
            summary=str(canonical.summary.get("base_summary", "")).strip(),
            skills_highlighted=skills_highlighted,
            experience=exp_items,
            education=list(canonical.education),
            certifications=list(canonical.certifications),
            projects=selected_projects,
            tailoring_notes="Deterministic keyword-prioritized canonical fallback.",
        )
