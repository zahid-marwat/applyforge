"""Workday ATS multi-step form adapter."""

from __future__ import annotations

from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class WorkdayAdapter(BasePortalAdapter):
    portal_name = "workday"

    def fill_application(
        self,
        *,
        page: Page,
        job: JobPosting,
        pdf_path: Path,
        auto_submit: bool,
    ) -> ApplyOutcome:
        page.goto(job.normalized_url, wait_until="domcontentloaded")
        self.session.human_delay(2.0, 3.5)

        # Click Apply -> Apply Manually / Use My Last Application
        for sel in [
            "a[data-automation-id='adventureButton']",
            "button[data-automation-id='adventureButton']",
            "a:has-text('Apply')",
        ]:
            btn = page.locator(sel).first
            if btn.count() > 0 and btn.is_visible():
                btn.click()
                self.session.human_delay(1.5, 2.5)
                break

        manual_btn = page.locator("a[data-automation-id='applyManually']").first
        if manual_btn.count() > 0 and manual_btn.is_visible():
            manual_btn.click()
            self.session.human_delay(2.0, 3.0)

        p = self.canonical.personal

        # Step 1: My Information
        self._safe_fill_first(page, ["input[data-automation-id='legalNameSection_firstName']"], str(p.get("first_name", "")))
        self._safe_fill_first(page, ["input[data-automation-id='legalNameSection_lastName']"], str(p.get("last_name", "")))
        self._safe_fill_first(page, ["input[data-automation-id='addressSection_addressLine1']", "input[data-automation-id='addressSection_city']"], str(p.get("city", "")))
        self._safe_fill_first(page, ["input[data-automation-id='addressSection_postalCode']"], str(p.get("postal_code", "")))
        self._safe_fill_first(page, ["input[data-automation-id='phone-number']"], str(p.get("phone", "")))

        # Resume upload (Step 2 / My Experience)
        for _step in range(4):
            self._safe_upload_file(
                page,
                ["input[data-automation-id='file-upload-input-ref']", "input[type='file']"],
                pdf_path,
            )
            self._answer_visible_textareas(page, job)

            submit_btn = page.locator("button[data-automation-id='bottom-navigation-submit-button']").first
            if submit_btn.count() > 0 and submit_btn.is_visible():
                break

            next_btn = page.locator("button[data-automation-id='bottom-navigation-next-button']").first
            if next_btn.count() > 0 and next_btn.is_visible():
                next_btn.click()
                self.session.human_delay(1.8, 3.2)
            else:
                break

        return self._finalize_submission(
            page=page,
            job=job,
            submit_selectors=[
                "button[data-automation-id='bottom-navigation-submit-button']",
                "button:has-text('Submit')",
            ],
            auto_submit=auto_submit,
        )
