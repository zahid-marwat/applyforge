"""Base portal adapter and LLM-assisted screening question answerer."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page
from pydantic import BaseModel

from automation.browser_session import BrowserSessionManager
from core.llm_client import ModelTier, StrataLLMClient
from core.models import CanonicalResume, JobPosting

logger = logging.getLogger(__name__)


class _ScreeningAnswer(BaseModel):
    answer: str


@dataclass
class ApplyOutcome:
    submitted: bool
    paused_for_review: bool
    screenshot_path: str = ""
    notes: str = ""


class ScreeningAnswerer:
    """Drafts authentic screening question answers grounded in CanonicalResume."""

    def __init__(
        self,
        canonical: CanonicalResume,
        llm_client: StrataLLMClient | None = None,
    ) -> None:
        self.canonical = canonical
        self.llm_client = llm_client or StrataLLMClient()

    def answer_question(self, *, question_text: str, job: JobPosting) -> str:
        q_low = question_text.lower()
        personal = self.canonical.personal
        links = self.canonical.links
        defaults = self.canonical.screening_defaults

        # Fast deterministic mapping for standard logistical fields
        if "linkedin" in q_low:
            return links.get("linkedin", "")
        if "github" in q_low:
            return links.get("github", "")
        if "portfolio" in q_low or "website" in q_low:
            return links.get("portfolio", "")
        if "salary" in q_low or "compensation" in q_low:
            return str(personal.get("desired_salary_usd", ""))
        if "sponsor" in q_low or "visa" in q_low:
            return "No" if not personal.get("requires_sponsorship", False) else "Yes"
        if "authorized" in q_low or "authorization" in q_low or "legally" in q_low:
            return "Yes"
        if "relocat" in q_low:
            return "Yes" if personal.get("willing_to_relocate", False) else "No"
        if "notice" in q_low or "start date" in q_low or "when can you start" in q_low:
            return str(personal.get("notice_period", "2 weeks"))
        if "why" in q_low and ("company" in q_low or "role" in q_low or "interest" in q_low):
            if defaults.get("why_this_role"):
                return str(defaults["why_this_role"]).strip()

        # Use precision tier LLM for open-ended screening questions in user's authentic voice
        try:
            tone = self.canonical.summary.get("voice_guidelines", {}).get(
                "tone", "Direct, concise, metric-driven"
            )
            res = self.llm_client.generate_json(
                system_prompt=(
                    "Answer this job application screening question in the candidate's first-person voice.\n"
                    f"Tone: {tone}.\n"
                    "Be truthful and cite ONLY facts from canonical_resume. Keep under 120 words."
                ),
                user_prompt=(
                    f"Role: {job.title} at {job.company}\n"
                    f"Question: {question_text}\n"
                    f"Candidate Facts:\n{self.canonical.model_dump_json(include={'personal', 'summary', 'experience', 'screening_defaults'})}"
                ),
                schema_model=_ScreeningAnswer,
                tier=ModelTier.PRECISION,
            )
            return res.answer.strip()
        except Exception as exc:
            logger.debug("LLM screening answer failed (%s); using default.", exc)
            return str(defaults.get("proud_project", personal.get("work_authorization", ""))).strip()


class BasePortalAdapter(ABC):
    """Abstract base class for ATS / job portal form automation."""

    portal_name: str = "generic"

    def __init__(
        self,
        *,
        session: BrowserSessionManager,
        canonical: CanonicalResume,
        llm_client: StrataLLMClient | None = None,
    ) -> None:
        self.session = session
        self.canonical = canonical
        self.answerer = ScreeningAnswerer(canonical, llm_client=llm_client)

    @abstractmethod
    def fill_application(
        self,
        *,
        page: Page,
        job: JobPosting,
        pdf_path: Path,
        auto_submit: bool,
    ) -> ApplyOutcome:
        """Navigate, populate form fields, upload resume PDF, screenshot, and optionally submit."""

    def _safe_fill_first(self, page: Page, selectors: list[str], value: str) -> bool:
        if not value:
            return False
        for sel in selectors:
            loc = page.locator(sel).first
            try:
                if loc.count() > 0 and loc.is_visible():
                    loc.click()
                    loc.fill(value)
                    self.session.human_delay(0.2, 0.6)
                    return True
            except Exception:
                continue
        return False

    def _safe_upload_file(self, page: Page, selectors: list[str], file_path: Path) -> bool:
        for sel in selectors:
            loc = page.locator(sel).first
            try:
                if loc.count() > 0:
                    loc.set_input_files(str(file_path))
                    self.session.human_delay(0.8, 1.6)
                    return True
            except Exception:
                continue
        return False

    def _answer_visible_textareas(self, page: Page, job: JobPosting) -> None:
        """Detect custom open-ended textarea questions and fill them using canonical voice."""
        textareas = page.locator("textarea")
        count = textareas.count()
        for idx in range(min(count, 8)):
            ta = textareas.nth(idx)
            try:
                if not ta.is_visible() or (ta.input_value() or "").strip():
                    continue
                label_text = self._infer_field_label(page, ta)
                if not label_text:
                    continue
                answer = self.answerer.answer_question(question_text=label_text, job=job)
                if answer:
                    ta.fill(answer)
                    self.session.human_delay(0.4, 0.9)
            except Exception:
                continue

    @staticmethod
    def _infer_field_label(page: Page, locator: object) -> str:
        try:
            el_id = locator.get_attribute("id")  # type: ignore[attr-defined]
            if el_id:
                lbl = page.locator(f"label[for='{el_id}']").first
                if lbl.count() > 0:
                    return lbl.inner_text().strip()
            aria = locator.get_attribute("aria-label")  # type: ignore[attr-defined]
            if aria:
                return aria.strip()
            placeholder = locator.get_attribute("placeholder")  # type: ignore[attr-defined]
            return (placeholder or "").strip()
        except Exception:
            return ""

    def _finalize_submission(
        self,
        *,
        page: Page,
        job: JobPosting,
        submit_selectors: list[str],
        auto_submit: bool,
    ) -> ApplyOutcome:
        screenshot_path = ""
        if self.session.config.automation.screenshot_before_submit:
            shot = self.session.capture_screenshot(
                page, f"{self.portal_name}_{job.company}_{job.title}"
            )
            screenshot_path = str(shot)

        if not auto_submit:
            logger.info(
                "review-each mode active for %s @ %s. Screenshot: %s",
                job.title,
                job.company,
                screenshot_path,
            )
            answer = input(
                f"\n[REVIEW] Ready to submit {job.title} @ {job.company}.\n"
                f"Inspect the open browser window (screenshot: {screenshot_path}).\n"
                "Type 'submit' to click Submit now, or press Enter to pause/skip: "
            ).strip().lower()
            if answer != "submit":
                return ApplyOutcome(
                    submitted=False,
                    paused_for_review=True,
                    screenshot_path=screenshot_path,
                    notes="Paused in review-each mode awaiting user confirmation.",
                )

        for sel in submit_selectors:
            btn = page.locator(sel).first
            try:
                if btn.count() > 0 and btn.is_visible() and btn.is_enabled():
                    self.session.human_delay(0.8, 1.8)
                    btn.click()
                    self.session.human_delay(2.0, 3.5)
                    return ApplyOutcome(
                        submitted=True,
                        paused_for_review=False,
                        screenshot_path=screenshot_path,
                        notes=f"Submitted via {self.portal_name} adapter.",
                    )
            except Exception as exc:
                logger.debug("Submit selector %s failed: %s", sel, exc)

        return ApplyOutcome(
            submitted=False,
            paused_for_review=True,
            screenshot_path=screenshot_path,
            notes="Submit button not found or disabled after form fill.",
        )
