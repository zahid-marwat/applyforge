"""BambooHR ATS form adapter."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class BambooHRAdapter(BasePortalAdapter):
    portal_name = "bamboohr"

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

        apply_btn = page.locator("button:has-text('Apply for This Job'), a:has-text('Apply for This Job')").first
        if apply_btn.count() > 0 and apply_btn.is_visible():
            try:
                apply_btn.click()
                self.session.human_delay(1.2, 2.0)
            except Exception:
                pass

        p = self.canonical.personal
        links = self.canonical.links

        self._safe_fill_first(page, ["input[name='firstName']", "input[id*='firstName']"], str(p.get("first_name", "")))
        self._safe_fill_first(page, ["input[name='lastName']", "input[id*='lastName']"], str(p.get("last_name", "")))
        self._safe_fill_first(page, ["input[name='email']", "input[type='email']"], str(p.get("email", "")))
        self._safe_fill_first(page, ["input[name='phone']", "input[type='tel']"], str(p.get("phone", "")))
        self._safe_fill_first(page, ["input[name='city']", "input[name*='location']"], str(p.get("city", "")))
        self._safe_fill_first(page, ["input[name*='website']", "input[name*='linkedin']"], links.get("linkedin", ""))
        self._safe_upload_file(page, ["input[type='file']"], pdf_path)

        self._answer_visible_textareas(page, job)

        return self._finalize_submission(
            page=page,
            job=job,
            submit_selectors=[
                "button[type='submit']:has-text('Submit Application')",
                "button[type='submit']",
            ],
            auto_submit=auto_submit,
        )
