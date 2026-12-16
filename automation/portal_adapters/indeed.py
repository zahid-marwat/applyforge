"""Indeed Smart Apply form adapter (uses authenticated persistent Chrome profile)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class IndeedAdapter(BasePortalAdapter):
    portal_name = "indeed"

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

        apply_btn = page.locator(
            "button#indeedApplyButton, button:has-text('Apply now'), a:has-text('Apply now')"
        ).first
        if apply_btn.count() == 0 or not apply_btn.is_visible():
            shot = self.session.capture_screenshot(page, f"indeed_external_{job.company}")
            return ApplyOutcome(
                submitted=False,
                paused_for_review=True,
                screenshot_path=str(shot),
                notes="Indeed Apply button not present (external company site or login required).",
            )

        apply_btn.click()
        self.session.human_delay(1.8, 3.0)

        p = self.canonical.personal
        for _ in range(5):
            self._safe_fill_first(page, ["input[name*='firstName']", "input[id*='firstName']"], str(p.get("first_name", "")))
            self._safe_fill_first(page, ["input[name*='lastName']", "input[id*='lastName']"], str(p.get("last_name", "")))
            self._safe_fill_first(page, ["input[type='email']", "input[name*='email']"], str(p.get("email", "")))
            self._safe_fill_first(page, ["input[type='tel']", "input[name*='phone']"], str(p.get("phone", "")))
            self._safe_upload_file(page, ["input[type='file']"], pdf_path)
            self._answer_visible_textareas(page, job)

            submit_btn = page.locator("button:has-text('Submit your application'), button[type='submit']:has-text('Submit')").first
            if submit_btn.count() > 0 and submit_btn.is_visible():
                break

            cont_btn = page.locator("button:has-text('Continue'), button:has-text('Next')").first
            if cont_btn.count() > 0 and cont_btn.is_visible():
                cont_btn.click()
                self.session.human_delay(1.4, 2.6)
            else:
                break

        return self._finalize_submission(
            page=page,
            job=job,
            submit_selectors=[
                "button:has-text('Submit your application')",
                "button[type='submit']:has-text('Submit')",
            ],
            auto_submit=auto_submit,
        )
