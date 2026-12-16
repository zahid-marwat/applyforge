"""Workable ATS form adapter."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class WorkableAdapter(BasePortalAdapter):
    portal_name = "workable"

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

        apply_btn = page.locator(
            "a[data-ui='apply-button'], button[data-ui='apply-button'], button:has-text('Apply for this job')"
        ).first
        if apply_btn.count() > 0 and apply_btn.is_visible():
            try:
                apply_btn.click()
                self.session.human_delay(1.2, 2.2)
            except Exception:
                pass

        p = self.canonical.personal
        links = self.canonical.links

        self._safe_upload_file(page, ["input[data-ui='resume']", "input[type='file']"], pdf_path)
        self._safe_fill_first(page, ["input[name='firstname']", "input[data-ui='firstname']"], str(p.get("first_name", "")))
        self._safe_fill_first(page, ["input[name='lastname']", "input[data-ui='lastname']"], str(p.get("last_name", "")))
        self._safe_fill_first(page, ["input[name='email']", "input[type='email']"], str(p.get("email", "")))
        self._safe_fill_first(page, ["input[name='phone']", "input[type='tel']"], str(p.get("phone", "")))
        self._safe_fill_first(page, ["input[name='address']", "input[name*='location']"], str(p.get("location", "")))
        self._safe_fill_first(page, ["input[name*='linkedin']", "input[aria-label*='LinkedIn']"], links.get("linkedin", ""))
        self._safe_fill_first(page, ["input[name*='github']", "input[aria-label*='GitHub']"], links.get("github", ""))

        self._answer_visible_textareas(page, job)

        return self._finalize_submission(
            page=page,
            job=job,
            submit_selectors=[
                "button[data-ui='submit-application']",
                "button[type='submit']:has-text('Submit application')",
                "button[type='submit']",
            ],
            auto_submit=auto_submit,
        )
