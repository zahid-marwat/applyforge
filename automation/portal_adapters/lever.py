"""Lever ATS form adapter."""

from __future__ import annotations

from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class LeverAdapter(BasePortalAdapter):
    portal_name = "lever"

    def fill_application(
        self,
        *,
        page: Page,
        job: JobPosting,
        pdf_path: Path,
        auto_submit: bool,
    ) -> ApplyOutcome:
        target_url = job.normalized_url
        if not target_url.endswith("/apply"):
            target_url = f"{target_url.rstrip('/')}/apply"

        page.goto(target_url, wait_until="domcontentloaded")
        self.session.human_delay(1.5, 2.8)

        p = self.canonical.personal
        links = self.canonical.links
        current_company = self.canonical.experience[0].company if self.canonical.experience else ""

        self._safe_upload_file(
            page,
            ["input[name='resume']", "input[type='file']"],
            pdf_path,
        )
        self._safe_fill_first(page, ["input[name='name']"], str(p.get("full_name", "")))
        self._safe_fill_first(page, ["input[name='email']", "input[type='email']"], str(p.get("email", "")))
        self._safe_fill_first(page, ["input[name='phone']", "input[type='tel']"], str(p.get("phone", "")))
        self._safe_fill_first(page, ["input[name='location']"], str(p.get("location", "")))
        self._safe_fill_first(page, ["input[name='org']"], current_company)
        self._safe_fill_first(page, ["input[name='urls[LinkedIn]']"], links.get("linkedin", ""))
        self._safe_fill_first(page, ["input[name='urls[GitHub]']"], links.get("github", ""))
        self._safe_fill_first(page, ["input[name='urls[Portfolio]']"], links.get("portfolio", ""))

        self._answer_visible_textareas(page, job)

        return self._finalize_submission(
            page=page,
            job=job,
            submit_selectors=[
                "button#btn-submit",
                "button[type='submit']:has-text('Submit application')",
                "button[type='submit']",
            ],
            auto_submit=auto_submit,
        )
