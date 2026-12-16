"""Canonical Fact Guardrail: Post-generation diff verifier against canonical_resume.yaml."""

from __future__ import annotations

import re

from core.ats_scorer import KNOWN_TECH_TERMS
from core.models import (
    CanonicalResume,
    FactCheckResult,
    FactCheckViolation,
    TailoredResume,
)

# Regex matching numeric metrics (percentages, multipliers, counts, currency, units)
METRIC_PATTERN = re.compile(
    r"(?:\$\s?\d+(?:[.,]\d+)?(?:\s?[kKmMbBtT])?|"
    r"\d+(?:[.,]\d+)?\s?%|"
    r"\d+(?:,\d{3})+(?:\.\d+)?|"
    r"\d+(?:\.\d+)?\s?(?:[kKmMbBtT]\b|x\b|ms\b|s\b|TB\b|GB\b|MB\b|minutes?\b|hours?\b|hrs?\b|weeks?\b|\+))"
)

# Standalone integer/decimal tokens (e.g. "12 enterprise workflows", "850 transactions")
NUMBER_TOKEN_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def _normalize_number(token: str) -> str:
    return token.strip().replace(",", "").lower()


class FactVerifier:
    """
    Post-generation guardrail comparing LLM-tailored resume output against
    profile/canonical_resume.yaml. Rejects unauthorized employers, dates,
    titles, degrees, certifications, metrics, or non-canonical tools/skills.
    """

    def __init__(self, canonical: CanonicalResume) -> None:
        self.canonical = canonical
        self._exp_by_id = {exp.id: exp for exp in canonical.experience}
        self._exp_by_company = {exp.company.strip().lower(): exp for exp in canonical.experience}
        self._allowed_skills_lower = self._collect_canonical_skills_and_terms()
        self._allowed_numbers = self._collect_canonical_numbers()

    def _collect_canonical_skills_and_terms(self) -> set[str]:
        """Collect all explicitly listed skills/tools plus any tech terms already in canonical prose."""
        allowed = {s.strip().lower() for s in self.canonical.all_canonical_skills()}
        canonical_prose_parts = [
            str(self.canonical.summary.get("headline", "")),
            str(self.canonical.summary.get("base_summary", "")),
        ]
        for exp in self.canonical.experience:
            canonical_prose_parts.append(exp.domain)
            for bullet in exp.bullets:
                canonical_prose_parts.append(bullet.text)
        for proj in self.canonical.projects:
            canonical_prose_parts.append(proj.summary)

        prose_lower = "\n".join(canonical_prose_parts).lower()
        for tech in KNOWN_TECH_TERMS:
            tech_low = tech.lower()
            pattern = rf"(?<![a-z0-9]){re.escape(tech_low)}(?![a-z0-9])"
            if re.search(pattern, prose_lower):
                allowed.add(tech_low)
        return allowed

    def _collect_canonical_numbers(self) -> set[str]:
        """Extract all verified numbers and date/year tokens from canonical_resume.yaml."""
        allowed: set[str] = set()
        texts: list[str] = [
            str(self.canonical.summary.get("base_summary", "")),
            str(self.canonical.summary.get("headline", "")),
        ]
        for exp in self.canonical.experience:
            texts.extend([exp.start_date, exp.end_date, exp.title, exp.company])
            for bullet in exp.bullets:
                texts.append(bullet.text)
                texts.extend(bullet.metrics)
        for edu in self.canonical.education:
            texts.extend([edu.graduation_year, edu.gpa, edu.degree])
        for cert in self.canonical.certifications:
            texts.append(cert.year)
        for proj in self.canonical.projects:
            texts.append(proj.summary)

        for text in texts:
            for m in NUMBER_TOKEN_PATTERN.findall(text):
                allowed.add(_normalize_number(m))
            for m in METRIC_PATTERN.findall(text):
                allowed.add(_normalize_number(m))
                for sub in NUMBER_TOKEN_PATTERN.findall(m):
                    allowed.add(_normalize_number(sub))
        return allowed

    def verify(self, tailored: TailoredResume) -> FactCheckResult:
        """Run all canonical guardrail checks and return detailed FactCheckResult."""
        violations: list[FactCheckViolation] = []

        self._check_experience(tailored, violations)
        self._check_education_and_certs(tailored, violations)
        self._check_projects(tailored, violations)
        self._check_skills(tailored, violations)
        self._check_metrics(tailored, violations)
        self._check_voice_and_banned_phrases(tailored, violations)

        return FactCheckResult(passed=len(violations) == 0, violations=violations)

    def _check_experience(
        self, tailored: TailoredResume, violations: list[FactCheckViolation]
    ) -> None:
        if not tailored.experience:
            violations.append(
                FactCheckViolation(
                    category="missing_experience",
                    message="Tailored resume must include verified work experience entries.",
                )
            )
            return

        for item in tailored.experience:
            canonical_exp = self._exp_by_id.get(item.id) or self._exp_by_company.get(
                item.company.strip().lower()
            )
            if canonical_exp is None:
                violations.append(
                    FactCheckViolation(
                        category="unauthorized_employer",
                        message=f"Employer '{item.company}' (id='{item.id}') does not exist in canonical_resume.yaml.",
                        found=item.company,
                    )
                )
                continue

            if item.company.strip().lower() != canonical_exp.company.strip().lower():
                violations.append(
                    FactCheckViolation(
                        category="altered_company",
                        message=(
                            f"Company name '{item.company}' does not match canonical "
                            f"'{canonical_exp.company}'."
                        ),
                        found=item.company,
                        expected=canonical_exp.company,
                    )
                )

            if item.title.strip().lower() != canonical_exp.title.strip().lower():
                violations.append(
                    FactCheckViolation(
                        category="altered_title",
                        message=(
                            f"Job title '{item.title}' at '{canonical_exp.company}' was altered; "
                            f"must remain '{canonical_exp.title}'."
                        ),
                        found=item.title,
                        expected=canonical_exp.title,
                    )
                )

            if (
                item.start_date.strip() != canonical_exp.start_date.strip()
                or item.end_date.strip() != canonical_exp.end_date.strip()
            ):
                violations.append(
                    FactCheckViolation(
                        category="altered_dates",
                        message=(
                            f"Dates '{item.start_date} - {item.end_date}' for '{canonical_exp.company}' "
                            f"must match canonical '{canonical_exp.start_date} - {canonical_exp.end_date}'."
                        ),
                        found=f"{item.start_date} - {item.end_date}",
                        expected=f"{canonical_exp.start_date} - {canonical_exp.end_date}",
                    )
                )

            if not item.bullets:
                violations.append(
                    FactCheckViolation(
                        category="empty_bullets",
                        message=f"Experience entry '{canonical_exp.company}' has no bullets.",
                    )
                )

    def _check_education_and_certs(
        self, tailored: TailoredResume, violations: list[FactCheckViolation]
    ) -> None:
        canonical_edu = {
            (e.institution.strip().lower(), e.degree.strip().lower(), e.graduation_year.strip())
            for e in self.canonical.education
        }
        for edu in tailored.education:
            key = (
                edu.institution.strip().lower(),
                edu.degree.strip().lower(),
                edu.graduation_year.strip(),
            )
            if key not in canonical_edu:
                violations.append(
                    FactCheckViolation(
                        category="unauthorized_education",
                        message=(
                            f"Education '{edu.degree} - {edu.institution} ({edu.graduation_year})' "
                            "is not in canonical_resume.yaml."
                        ),
                        found=str(key),
                    )
                )

        canonical_certs = {
            (c.name.strip().lower(), c.issuer.strip().lower(), c.year.strip())
            for c in self.canonical.certifications
        }
        for cert in tailored.certifications:
            key = (cert.name.strip().lower(), cert.issuer.strip().lower(), cert.year.strip())
            if key not in canonical_certs:
                violations.append(
                    FactCheckViolation(
                        category="unauthorized_certification",
                        message=(
                            f"Certification '{cert.name}' ({cert.issuer}, {cert.year}) "
                            "is not in canonical_resume.yaml."
                        ),
                        found=cert.name,
                    )
                )

    def _check_projects(
        self, tailored: TailoredResume, violations: list[FactCheckViolation]
    ) -> None:
        canonical_projects = {p.name.strip().lower(): p for p in self.canonical.projects}
        for proj in tailored.projects:
            if proj.name.strip().lower() not in canonical_projects:
                violations.append(
                    FactCheckViolation(
                        category="unauthorized_project",
                        message=(
                            f"Project '{proj.name}' does not exist in canonical_resume.yaml."
                        ),
                        found=proj.name,
                    )
                )

    def _check_skills(
        self, tailored: TailoredResume, violations: list[FactCheckViolation]
    ) -> None:
        # 1. Every explicitly listed skill in skills_highlighted must be canonical
        for category, items in tailored.skills_highlighted.items():
            for skill in items:
                if skill.strip().lower() not in self._allowed_skills_lower:
                    violations.append(
                        FactCheckViolation(
                            category="unauthorized_skill",
                            message=(
                                f"Skill '{skill}' in category '{category}' is not in "
                                "canonical_resume.yaml skills/tools inventory."
                            ),
                            found=skill,
                        )
                    )

        # 2. Scan narrative text for known technical tools absent from canonical inventory
        narrative_chunks = [tailored.headline, tailored.summary]
        for exp in tailored.experience:
            narrative_chunks.extend(exp.bullets)
        narrative_lower = "\n".join(narrative_chunks).lower()

        for tech in KNOWN_TECH_TERMS:
            tech_low = tech.lower()
            if tech_low in self._allowed_skills_lower:
                continue
            # Also permit substrings of canonical skills (e.g., "API" or "Sheets")
            if any(tech_low in allowed for allowed in self._allowed_skills_lower):
                continue
            pattern = rf"(?<![a-z0-9]){re.escape(tech_low)}(?![a-z0-9])"
            if re.search(pattern, narrative_lower):
                violations.append(
                    FactCheckViolation(
                        category="unauthorized_tool_claim",
                        message=(
                            f"Narrative mentions tool/technology '{tech}', which is absent from "
                            "canonical_resume.yaml."
                        ),
                        found=tech,
                    )
                )

    def _check_metrics(
        self, tailored: TailoredResume, violations: list[FactCheckViolation]
    ) -> None:
        """Ensure no numeric metrics or counts were fabricated or altered."""
        texts_to_check = [tailored.summary]
        for exp in tailored.experience:
            texts_to_check.extend(exp.bullets)

        for text in texts_to_check:
            for num in NUMBER_TOKEN_PATTERN.findall(text):
                norm = _normalize_number(num)
                if norm not in self._allowed_numbers:
                    violations.append(
                        FactCheckViolation(
                            category="unauthorized_metric",
                            message=(
                                f"Numeric claim '{num}' in '{text[:90]}...' does not match any "
                                "verified metric or number in canonical_resume.yaml."
                            ),
                            found=num,
                        )
                    )

    def _check_voice_and_banned_phrases(
        self, tailored: TailoredResume, violations: list[FactCheckViolation]
    ) -> None:
        avoid = self.canonical.summary.get("voice_guidelines", {}).get("avoid_phrases", [])
        full_text = tailored.to_plain_text().lower()
        for phrase in avoid:
            if phrase and phrase.lower() in full_text:
                violations.append(
                    FactCheckViolation(
                        category="voice_guideline_violation",
                        message=f"Tailored resume used disallowed cliché phrase '{phrase}'.",
                        found=phrase,
                    )
                )
