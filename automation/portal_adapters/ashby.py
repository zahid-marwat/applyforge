"""Ashby ATS form adapter."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class AshbyAdapter(BasePortalAdapter):
    portal_name = "ashby"

    def fill_application(
        self,
        *,
        page: Page,
        job: JobPosting,
        pdf_path: Path,
        auto_submit: bool,
    ) -> ApplyOutcome:
        target_url = job.normalized_url
        if not target_url.endswith("/application"):
            target_url = f"{target_url.rstrip('/')}/application"

        page.goto(target_url, wait_until="domcontentloaded")
        self.session.human_delay(1.5, 2.8)

        apply_btn = page.locator("a:has-text('Apply for this job'), button:has-text('Apply for this job')").first
        if apply_btn.count() > 0 and apply_btn.is_visible():
            try:
                apply_btn.click()
                self.session.human_delay(1.0, 2.0)
            except Exception:
                pass

        p = self.canonical.personal
        links = self.canonical.links

        self._safe_fill_first(
            page,
            ["input[name='_systemfield_name']", "input[placeholder*='Name']", "input[aria-label*='Name']"],
            str(p.get("full_name", "")),
        )
        self._safe_fill_first(
            page,
            ["input[name='_systemfield_email']", "input[type='email']"],
            str(p.get("email", "")),
        )
        self._safe_fill_first(page, ["input[type='tel']", "input[name*='phone']"], str(p.get("phone", "")))
        self._safe_fill_first(page, ["input[name*='location']", "input[aria-label*='Location']"], str(p.get("location", "")))
        self._safe_upload_file(page, ["input[type='file']"], pdf_path)

        self._safe_fill_first(page, ["input[aria-label*='LinkedIn']", "input[name*='linkedin']"], links.get("linkedin", ""))
        self._safe_fill_first(page, ["input[aria-label*='GitHub']", "input[name*='github']"], links.get("github", ""))
        self._safe_fill_first(page, ["input[aria-label*='Portfolio']", "input[aria-label*='Website']"], links.get("portfolio", ""))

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
