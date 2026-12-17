"""ATS keyword extraction and baseline vs. tailored match scoring."""

from __future__ import annotations

import logging
import re
from typing import Sequence

from pydantic import BaseModel, Field

from core.llm_client import ModelTier, OllamaLLMClient
from core.models import ATSReport, CanonicalResume, TailoredResume

logger = logging.getLogger(__name__)

# Curated technical skills & domain dictionary for deterministic zero-latency extraction
KNOWN_TECH_TERMS: tuple[str, ...] = (
    "Python",
    "TypeScript",
    "JavaScript",
    "Go",
    "Rust",
    "Java",
    "C++",
    "MATLAB",
    "SQL",
    "Bash",
    "HTML",
    "CSS",
    "React",
    "Electron",
    "FastAPI",
    "Django",
    "Flask",
    "Pydantic",
    "Playwright",
    "Selenium",
    "Puppeteer",
    "PyTorch",
    "Pandas",
    "NumPy",
    "TensorFlow",
    "JAX",
    "scikit-learn",
    "Computer Vision",
    "Machine Learning",
    "Data Annotation",
    "Power BI",
    "Tableau",
    "ArcGIS",
    "ArcGIS Pro",
    "Cybersecurity",
    "Simulink",
    "LangChain",
    "LlamaIndex",
    "HuggingFace",
    "Transformers",
    "vLLM",
    "Ollama",
    "OpenAI API",
    "Gemini API",
    "LLM",
    "LLMs",
    "RAG",
    "Fine-tuning",
    "Structured Outputs",
    "Prompt Engineering",
    "LLM Routing",
    "Evaluation",
    "Docker",
    "Kubernetes",
    "Terraform",
    "AWS",
    "GCP",
    "Azure",
    "PostgreSQL",
    "SQLite",
    "Redis",
    "Kafka",
    "Spark",
    "Snowflake",
    "BigQuery",
    "Airflow",
    "GitHub Actions",
    "CI/CD",
    "OpenTelemetry",
    "REST APIs",
    "GraphQL",
    "gRPC",
    "Microservices",
    "Distributed Systems",
    "Jinja2",
    "WeasyPrint",
    "Google Sheets API",
    "Linux",
)

STOPWORDS: set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "will", "have", "your",
    "are", "you", "our", "work", "team", "role", "experience", "years", "using",
    "build", "building", "design", "develop", "engineering", "engineer", "strong",
    "skills", "required", "preferred", "ability", "including", "such", "about",
    "across", "into", "more", "than", "other", "well", "must", "plus", "bonus",
    "degree", "computer", "science", "related", "field", "working", "system",
    "systems", "software", "platform", "production", "scale", "high", "data",
}


class ExtractedJDKeywords(BaseModel):
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    domain_keywords: list[str] = Field(default_factory=list)


class ATSScorer:
    """Extracts JD keywords and computes baseline vs. tailored ATS scores."""

    def __init__(self, llm_client: OllamaLLMClient | None = None) -> None:
        self.llm_client = llm_client

    @staticmethod
    def _contains_term(text_lower: str, term: str) -> bool:
        escaped = re.escape(term.lower())
        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        return bool(re.search(pattern, text_lower))

    def extract_keywords_deterministic(self, jd_text: str) -> ExtractedJDKeywords:
        """Fast regex + frequency extractor for skills, tools, and domain keywords."""
        jd_lower = jd_text.lower()
        found_terms: list[str] = []
        for term in KNOWN_TECH_TERMS:
            if self._contains_term(jd_lower, term):
                found_terms.append(term)

        # Split rough required vs preferred sections if headers exist
        pref_idx = jd_lower.find("preferred")
        nice_idx = jd_lower.find("nice to have")
        split_idx = min([i for i in (pref_idx, nice_idx) if i != -1], default=-1)

        required: list[str] = []
        preferred: list[str] = []
        for term in found_terms:
            pos = jd_lower.find(term.lower())
            if split_idx != -1 and pos > split_idx:
                preferred.append(term)
            else:
                required.append(term)

        # Extract high-signal domain bigrams / capitalized phrases not already in found_terms
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-\+\.]{2,}", jd_text)
        freq: dict[str, int] = {}
        found_lower = {t.lower() for t in found_terms}
        for tok in tokens:
            low = tok.lower()
            if low in STOPWORDS or low in found_lower or len(low) < 4:
                continue
            freq[low] = freq.get(low, 0) + 1

        domain_candidates = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)
        domain_keywords = [word for word, count in domain_candidates if count >= 2][:10]

        return ExtractedJDKeywords(
            required_skills=required,
            preferred_skills=preferred,
            domain_keywords=domain_keywords,
        )

    def extract_keywords(self, jd_text: str, use_llm: bool = False) -> ExtractedJDKeywords:
        """Extract JD keywords deterministically, optionally enriched via fast LLM tier."""
        det = self.extract_keywords_deterministic(jd_text)
        if not use_llm or self.llm_client is None:
            return det

        try:
            llm_kw = self.llm_client.generate_json(
                system_prompt=(
                    "You are an ATS keyword extraction engine. Extract concise, exact skills, "
                    "tools, and domain keywords from the Job Description. Do not invent terms "
                    "not present in the JD."
                ),
                user_prompt=f"Job Description:\n{jd_text[:6000]}",
                schema_model=ExtractedJDKeywords,
                tier=ModelTier.FAST,
            )
            # Merge deterministic and LLM-extracted lists cleanly
            req = _dedup_preserve([*det.required_skills, *llm_kw.required_skills])
            pref = _dedup_preserve(
                [t for t in [*det.preferred_skills, *llm_kw.preferred_skills] if t not in req]
            )
            dom = _dedup_preserve([*det.domain_keywords, *llm_kw.domain_keywords])[:12]
            return ExtractedJDKeywords(
                required_skills=req,
                preferred_skills=pref,
                domain_keywords=dom,
            )
        except Exception as exc:
            logger.debug("LLM keyword enrichment failed, using deterministic extraction: %s", exc)
            return det

    @staticmethod
    def canonical_to_plain_text(canonical: CanonicalResume) -> str:
        parts = [
            canonical.summary.get("headline", ""),
            canonical.summary.get("base_summary", ""),
        ]
        for group, items in canonical.skills.items():
            parts.append(f"{group}: {', '.join(items)}")
        for exp in canonical.experience:
            parts.append(f"{exp.title} at {exp.company} ({exp.start_date} - {exp.end_date})")
            for bullet in exp.bullets:
                parts.append(bullet.text)
                if bullet.tools:
                    parts.append(", ".join(bullet.tools))
        for edu in canonical.education:
            parts.append(f"{edu.degree} {edu.institution}")
        for cert in canonical.certifications:
            parts.append(f"{cert.name} {cert.issuer}")
        for proj in canonical.projects:
            parts.append(f"{proj.name}: {proj.summary} {', '.join(proj.tools)}")
        return "\n".join(parts)

    def _score_text(
        self, resume_text: str, keywords: ExtractedJDKeywords
    ) -> tuple[float, list[str], list[str]]:
        """Weighted ATS score (60% required, 20% preferred, 20% domain keywords)."""
        text_lower = resume_text.lower()
        all_buckets: list[tuple[Sequence[str], float]] = [
            (keywords.required_skills, 0.60),
            (keywords.preferred_skills, 0.20),
            (keywords.domain_keywords, 0.20),
        ]

        total_weight = 0.0
        earned_weight = 0.0
        matched: list[str] = []
        missing: list[str] = []

        for bucket, weight in all_buckets:
            if not bucket:
                continue
            total_weight += weight
            hits = 0
            for kw in bucket:
                if self._contains_term(text_lower, kw):
                    hits += 1
                    matched.append(kw)
                else:
                    missing.append(kw)
            earned_weight += weight * (hits / len(bucket))

        if total_weight == 0.0:
            return (100.0, [], [])

        score = round((earned_weight / total_weight) * 100.0, 2)
        return (score, _dedup_preserve(matched), _dedup_preserve(missing))

    def evaluate(
        self,
        *,
        jd_text: str,
        canonical: CanonicalResume,
        tailored: TailoredResume | None = None,
        use_llm_extraction: bool = False,
    ) -> ATSReport:
        """Compute baseline ATS score and (if provided) tailored ATS score."""
        kw = self.extract_keywords(jd_text, use_llm=use_llm_extraction)
        baseline_text = self.canonical_to_plain_text(canonical)
        baseline_score, base_matched, base_missing = self._score_text(baseline_text, kw)

        if tailored is None:
            return ATSReport(
                required_skills=kw.required_skills,
                preferred_skills=kw.preferred_skills,
                domain_keywords=kw.domain_keywords,
                baseline_score=baseline_score,
                tailored_score=baseline_score,
                score_delta=0.0,
                matched_keywords=base_matched,
                missing_keywords=base_missing,
            )

        tailored_score, tail_matched, tail_missing = self._score_text(
            tailored.to_plain_text(), kw
        )
        return ATSReport(
            required_skills=kw.required_skills,
            preferred_skills=kw.preferred_skills,
            domain_keywords=kw.domain_keywords,
            baseline_score=baseline_score,
            tailored_score=tailored_score,
            score_delta=round(tailored_score - baseline_score, 2),
            matched_keywords=tail_matched,
            missing_keywords=tail_missing,
        )


def _dedup_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = item.strip()
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            out.append(norm)
    return out
