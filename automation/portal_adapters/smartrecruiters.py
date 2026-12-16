"""SmartRecruiters ATS form adapter."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class SmartRecruitersAdapter(BasePortalAdapter):
    portal_name = "smartrecruiters"

    def fill_application(
        self,
        *,
        page: Page,
        job: JobPosting,
        pdf_path: Path,
        auto_submit: bool,
    ) -> ApplyOutcome:
        page.goto(job.normalized_url, wait_until="domcontentloaded")
        self.session.human_delay(1.5, 2.8)

        apply_btn = page.locator("a#st-apply, button#st-apply, a:has-text(\"I'm interested\")").first
        if apply_btn.count() > 0 and apply_btn.is_visible():
            try:
                apply_btn.click()
                self.session.human_delay(1.5, 2.5)
            except Exception:
                pass

        p = self.canonical.personal
        links = self.canonical.links

        self._safe_upload_file(page, ["input[type='file']"], pdf_path)
        self._safe_fill_first(page, ["input[name='firstName']", "input[id*='firstName']"], str(p.get("first_name", "")))
        self._safe_fill_first(page, ["input[name='lastName']", "input[id*='lastName']"], str(p.get("last_name", "")))
        self._safe_fill_first(page, ["input[name='email']", "input[type='email']"], str(p.get("email", "")))
        self._safe_fill_first(page, ["input[name='phoneNumber']", "input[type='tel']"], str(p.get("phone", "")))
        self._safe_fill_first(page, ["input[name='location']", "input[id*='location']"], str(p.get("location", "")))
        self._safe_fill_first(page, ["input[name*='linkedin']", "input[aria-label*='LinkedIn']"], links.get("linkedin", ""))
        self._safe_fill_first(page, ["input[name*='website']", "input[aria-label*='Website']"], links.get("portfolio", ""))

        self._answer_visible_textareas(page, job)

        return self._finalize_submission(
            page=page,
            job=job,
            submit_selectors=[
                "button[data-test='footer-submit']",
                "button[type='submit']:has-text('Submit')",
                "button[type='submit']",
            ],
            auto_submit=auto_submit,
        )
