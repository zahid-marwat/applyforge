"""Persistent Chrome profile Playwright launcher with stealth, jitter, and rate limiting."""

from __future__ import annotations

import logging
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from playwright.sync_api import BrowserContext, Page

from core.config import AppConfig, load_app_config, resolve_path
from tracking.sheets_logger import ApplicationTracker

logger = logging.getLogger(__name__)


def apply_stealth_if_enabled(page: Page, enabled: bool = True) -> None:
    """Apply playwright-stealth across v1 (stealth_sync) and v2 (Stealth) APIs."""
    if not enabled:
        return
    try:
        import playwright_stealth

        if hasattr(playwright_stealth, "stealth_sync"):
            playwright_stealth.stealth_sync(page)
            return
        if hasattr(playwright_stealth, "Stealth"):
            playwright_stealth.Stealth().apply_stealth_sync(page)
            return
    except Exception as exc:
        logger.debug("playwright-stealth application skipped: %s", exc)


def detect_linkedin_security_challenge(page: Page) -> str | None:
    """Inspect LinkedIn URL and visible text for login walls, CAPTCHAs, or invitation limits."""
    try:
        current_url = (page.url or "").lower()
    except Exception:
        current_url = ""

    if any(token in current_url for token in ("/checkpoint/", "/uas/login", "/authwall", "captcha")):
        return f"LinkedIn security/login wall detected ({page.url}). Sign in manually via Open Chrome Profile."

    try:
        body_text = page.locator("body").inner_text(timeout=2500).lower()
    except Exception:
        body_text = ""

    markers = (
        ("security verification", "LinkedIn Security Verification challenge detected."),
        ("quick security check", "LinkedIn quick security check / CAPTCHA detected."),
        ("verify you're human", "LinkedIn human verification challenge detected."),
        ("weekly invitation limit", "LinkedIn weekly invitation limit warning detected."),
        ("reached the weekly limit", "LinkedIn weekly invitation limit reached."),
        ("temporarily restricted", "LinkedIn account restriction notice detected."),
        ("unusual activity", "LinkedIn unusual activity warning detected."),
    )
    for snippet, reason in markers:
        if snippet in body_text:
            return reason
    return None


class BrowserSessionManager:
    """
    Launches Playwright attached to a persistent local Chrome/Chromium user profile
    (`--user-data-dir`) with anti-bot delays, screenshots, and daily rate caps.
    """

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        tracker: ApplicationTracker | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self.tracker = tracker or ApplicationTracker(self.config)
        self.user_data_dir = resolve_path(self.config.env.chrome_user_data_dir)
        self.screenshots_dir = resolve_path(self.config.paths.screenshots_dir)
        self.user_data_dir.mkdir(parents=True, exist_ok=True)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)

    def can_submit_more_today(self) -> tuple[bool, int, int]:
        """Enforce daily application cap."""
        submitted = self.tracker.count_submitted_today()
        cap = self.config.automation.max_daily_applications
        return (submitted < cap, submitted, cap)

    def should_auto_submit(
        self,
        *,
        portal: str,
        tailored_ats_score: float,
        cli_execution_mode: str | None = None,
    ) -> bool:
        """
        Determine whether to auto-submit or pause in `review-each` mode.
        `auto-submit` only activates when explicitly selected, portal is whitelisted,
        and tailored ATS score exceeds `auto_submit_min_ats_score`.
        """
        mode = (cli_execution_mode or self.config.automation.execution_mode).lower()
        if mode != "auto-submit":
            return False

        whitelisted = {p.lower() for p in self.config.automation.auto_submit_whitelisted_portals}
        if portal.lower() not in whitelisted:
            logger.info(
                "Portal '%s' is not whitelisted for auto-submit; forcing review-each.",
                portal,
            )
            return False

        min_score = self.config.automation.auto_submit_min_ats_score
        if tailored_ats_score < min_score:
            logger.info(
                "ATS score %.2f below auto-submit threshold %.2f; forcing review-each.",
                tailored_ats_score,
                min_score,
            )
            return False

        return True

    def human_delay(self, min_sec: float | None = None, max_sec: float | None = None) -> None:
        low = min_sec if min_sec is not None else self.config.automation.min_action_delay_sec
        high = max_sec if max_sec is not None else self.config.automation.max_action_delay_sec
        time.sleep(random.uniform(low, max(low, high)))

    def human_type(self, page: Page, selector: object, text: str) -> None:
        locator = page.locator(selector).first if isinstance(selector, str) else selector
        self.human_move_and_click(page, locator)
        self.human_delay(0.25, 0.55)
        try:
            locator.fill("")  # type: ignore[attr-defined]
        except Exception:
            pass
        base_low = max(45, self.config.automation.min_typing_delay_ms)
        base_high = max(base_low + 25, self.config.automation.max_typing_delay_ms)
        # Type word chunks so character cadence varies and includes human micro-pauses
        words = text.split(" ")
        for idx, word in enumerate(words):
            chunk = word if idx == len(words) - 1 else f"{word} "
            delay_ms = random.randint(base_low, base_high)
            locator.type(chunk, delay=delay_ms)  # type: ignore[attr-defined]
            if idx > 0 and idx % random.randint(5, 8) == 0:
                time.sleep(random.uniform(0.18, 0.42))

    def human_scroll(self, page: Page, *, down_px: int = 550, steps: int = 4) -> None:
        """Scroll smoothly in uneven increments with short reading pauses."""
        remaining = down_px
        for idx in range(max(1, steps)):
            if idx == steps - 1:
                delta = remaining
            else:
                share = random.uniform(0.18, 0.36)
                delta = int(down_px * share)
                remaining -= delta
            try:
                page.mouse.wheel(0, delta)
            except Exception:
                break
            time.sleep(random.uniform(0.35, 0.95))

    def human_move_and_click(self, page: Page, locator: object) -> None:
        """Move pointer smoothly toward an element's interior before clicking."""
        try:
            box = locator.bounding_box()  # type: ignore[attr-defined]
            if box and box.get("width", 0) > 2 and box.get("height", 0) > 2:
                target_x = box["x"] + box["width"] * random.uniform(0.3, 0.7)
                target_y = box["y"] + box["height"] * random.uniform(0.3, 0.7)
                page.mouse.move(target_x, target_y, steps=random.randint(6, 14))
                time.sleep(random.uniform(0.08, 0.24))
        except Exception:
            pass
        locator.click()  # type: ignore[attr-defined]

    def capture_screenshot(self, page: Page, name_prefix: str) -> Path:
        stamp = int(time.time())
        safe_prefix = "".join(c if c.isalnum() or c in "-_" else "_" for c in name_prefix)[:48]
        out_path = self.screenshots_dir / f"{safe_prefix}_{stamp}.png"
        page.screenshot(path=str(out_path), full_page=True)
        return out_path

    @contextmanager
    def open_persistent_context(self) -> Iterator[BrowserContext]:
        """Launch Chrome/Chromium with persistent --user-data-dir and stealth defaults."""
        from playwright.sync_api import sync_playwright

        channel = (self.config.env.chrome_channel or "chrome").strip()
        headless = self.config.env.headless
        launch_args = [
            "--disable-blink-features=AutomationControlled",
            "--no-first-run",
            "--no-default-browser-check",
        ]

        with sync_playwright() as pw:
            viewport_w = random.randint(1340, 1440)
            viewport_h = random.randint(840, 920)
            launch_kwargs = {
                "user_data_dir": str(self.user_data_dir),
                "headless": headless,
                "args": launch_args,
                "viewport": {"width": viewport_w, "height": viewport_h},
                "slow_mo": random.randint(35, 65),
            }
            if channel and channel.lower() != "chromium":
                launch_kwargs["channel"] = channel

            try:
                context = pw.chromium.launch_persistent_context(**launch_kwargs)
            except Exception as exc:
                logger.warning(
                    "Failed launching channel '%s' (%s); falling back to bundled Chromium.",
                    channel,
                    exc,
                )
                launch_kwargs.pop("channel", None)
                context = pw.chromium.launch_persistent_context(**launch_kwargs)

            context.set_default_timeout(self.config.automation.page_load_timeout_ms)
            try:
                yield context
            finally:
                context.close()

    def new_stealth_page(self, context: BrowserContext) -> Page:
        page = context.pages[0] if context.pages else context.new_page()
        apply_stealth_if_enabled(page, enabled=self.config.automation.use_stealth)
        return page
