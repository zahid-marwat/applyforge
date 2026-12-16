"""LinkedIn Easy Apply modal adapter (uses authenticated persistent Chrome profile)."""

from __future__ import annotations

from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

from automation.browser_session import detect_linkedin_security_challenge
from automation.linkedin_outreach import discover_hiring_team_profiles
from automation.portal_adapters.base import ApplyOutcome, BasePortalAdapter
from core.models import JobPosting


class LinkedInAdapter(BasePortalAdapter):
    portal_name = "linkedin"

    def fill_application(
        self,
        *,
        page: Page,
        job: JobPosting,
        pdf_path: Path,
        auto_submit: bool,
    ) -> ApplyOutcome:
        page.goto(job.normalized_url, wait_until="domcontentloaded")
        self.session.human_delay(2.5, 4.5)

        challenge = detect_linkedin_security_challenge(page)
        if challenge:
            shot = self.session.capture_screenshot(page, f"linkedin_checkpoint_{job.company}")
            return ApplyOutcome(
                submitted=False,
                paused_for_review=True,
                screenshot_path=str(shot),
                notes=challenge,
            )

        # Gentle reading scroll & extract any visible hiring-team profile for safe follow-up
        self.session.human_scroll(page, down_px=380, steps=3)
        hiring_profiles = discover_hiring_team_profiles(page)

        easy_apply = page.locator(
            "button.jobs-apply-button, button:has-text('Easy Apply')"
        ).first
        if easy_apply.count() == 0 or not easy_apply.is_visible():
            shot = self.session.capture_screenshot(page, f"linkedin_no_easy_apply_{job.company}")
            extra = f" | Hiring team: {', '.join(hiring_profiles)}" if hiring_profiles else ""
            return ApplyOutcome(
                submitted=False,
                paused_for_review=True,
                screenshot_path=str(shot),
                notes=f"Easy Apply button not available (external apply or login required).{extra}",
            )

        self.session.human_move_and_click(page, easy_apply)
        self.session.human_delay(1.5, 2.8)

        p = self.canonical.personal

        # Navigate multi-step Easy Apply modal up to Review step
        for _ in range(6):
            self._safe_fill_first(
                page,
                ["input[id*='phoneNumber']", "input[name*='phone']"],
                str(p.get("phone", "")),
            )
            self._safe_fill_first(
                page,
                ["input[id*='email']", "input[type='email']"],
                str(p.get("email", "")),
            )
            self._safe_upload_file(page, ["input[type='file']"], pdf_path)
            self._answer_visible_textareas(page, job)

            submit_btn = page.locator("button[aria-label='Submit application'], button:has-text('Submit application')").first
            if submit_btn.count() > 0 and submit_btn.is_visible():
                break

            review_btn = page.locator("button[aria-label='Review your application'], button:has-text('Review')").first
            if review_btn.count() > 0 and review_btn.is_visible():
                self.session.human_move_and_click(page, review_btn)
                self.session.human_delay(1.2, 2.4)
                continue

            next_btn = page.locator("button[aria-label='Continue to next step'], button:has-text('Next')").first
            if next_btn.count() > 0 and next_btn.is_visible():
                self.session.human_move_and_click(page, next_btn)
                self.session.human_delay(1.2, 2.4)
            else:
                break

        outcome = self._finalize_submission(
            page=page,
            job=job,
            submit_selectors=[
                "button[aria-label='Submit application']",
                "button:has-text('Submit application')",
            ],
            auto_submit=auto_submit,
        )
        if hiring_profiles:
            outcome.notes = f"{outcome.notes} | Hiring team: {', '.join(hiring_profiles)}".strip(" |")
        return outcome
