"""Greenhouse ATS form adapter."""

from __future__ import annotations

from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class GreenhouseAdapter(BasePortalAdapter):
    portal_name = "greenhouse"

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

        # Some Greenhouse boards have an "Apply" button before revealing the form
        apply_btn = page.locator("a#apply_button, button:has-text('Apply')").first
        if apply_btn.count() > 0 and apply_btn.is_visible():
            try:
                apply_btn.click()
                self.session.human_delay(1.0, 2.0)
            except Exception:
                pass

        p = self.canonical.personal
        links = self.canonical.links

        self._safe_fill_first(page, ["#first_name", "input[name*='first_name']"], str(p.get("first_name", "")))
        self._safe_fill_first(page, ["#last_name", "input[name*='last_name']"], str(p.get("last_name", "")))
        self._safe_fill_first(page, ["#email", "input[name*='email']", "input[type='email']"], str(p.get("email", "")))
        self._safe_fill_first(page, ["#phone", "input[name*='phone']", "input[type='tel']"], str(p.get("phone", "")))
        self._safe_fill_first(page, ["#job_application_location", "input[id*='location']"], str(p.get("location", "")))

        self._safe_upload_file(
            page,
            ["input[type='file'][name*='resume']", "#resume", "input[type='file']"],
            pdf_path,
        )

        # Common custom URL text inputs on Greenhouse
        self._safe_fill_first(page, ["input[aria-label*='LinkedIn']", "input[name*='linkedin']"], links.get("linkedin", ""))
        self._safe_fill_first(page, ["input[aria-label*='GitHub']", "input[name*='github']"], links.get("github", ""))
        self._safe_fill_first(page, ["input[aria-label*='Website']", "input[aria-label*='Portfolio']"], links.get("portfolio", ""))

        self._answer_visible_textareas(page, job)

        return self._finalize_submission(
            page=page,
            job=job,
            submit_selectors=[
                "#submit_app",
                "button[type='submit']:has-text('Submit')",
                "input[type='submit']",
            ],
            auto_submit=auto_submit,
        )
