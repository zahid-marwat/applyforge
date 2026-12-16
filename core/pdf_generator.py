"""Jinja2 HTML/CSS to ATS-parseable PDF resume generator."""

from __future__ import annotations

import logging
import re
from datetime import date
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from core.config import AppConfig, load_app_config, resolve_path
from core.models import CanonicalResume, TailoredResume

logger = logging.getLogger(__name__)


def _slugify(value: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return (cleaned[:max_len].strip("_") or "item")


class PDFGenerator:
    """Renders a TailoredResume into a clean single-column ATS-friendly PDF."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_app_config()
        template_path = resolve_path(self.config.paths.resume_template)
        self.template_dir = template_path.parent
        self.template_name = template_path.name
        self.env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=select_autoescape(["html", "xml"]),
        )

    def render_html(self, *, canonical: CanonicalResume, tailored: TailoredResume) -> str:
        template = self.env.get_template(self.template_name)
        return template.render(
            personal=canonical.personal,
            links=canonical.links,
            tailored=tailored,
        )

    def build_output_path(
        self,
        *,
        company: str,
        role: str,
        output_dir: str | Path | None = None,
        run_date: date | None = None,
    ) -> Path:
        target_dir = resolve_path(output_dir or self.config.paths.resumes_output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = (run_date or date.today()).isoformat()
        filename = f"{_slugify(company)}_{_slugify(role)}_{stamp}.pdf"
        return target_dir / filename

    def generate_pdf(
        self,
        *,
        canonical: CanonicalResume,
        tailored: TailoredResume,
        company: str,
        role: str,
        output_path: str | Path | None = None,
    ) -> Path:
        """Compile HTML/CSS via WeasyPrint (with Chromium fallback on Windows/missing GTK)."""
        html_content = self.render_html(canonical=canonical, tailored=tailored)
        pdf_path = (
            Path(output_path)
            if output_path is not None
            else self.build_output_path(company=company, role=role)
        )
        pdf_path.parent.mkdir(parents=True, exist_ok=True)

        # Save companion HTML for inspection/debugging
        html_path = pdf_path.with_suffix(".html")
        html_path.write_text(html_content, encoding="utf-8")

        try:
            from weasyprint import HTML

            HTML(string=html_content, base_url=str(self.template_dir)).write_pdf(str(pdf_path))
            logger.info("Generated ATS resume PDF via WeasyPrint: %s", pdf_path)
            return pdf_path
        except Exception as weasy_err:
            logger.warning(
                "WeasyPrint unavailable or missing GTK/Pango runtime (%s); "
                "attempting Playwright Chromium PDF fallback.",
                weasy_err,
            )

        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.set_content(html_content, wait_until="load")
                page.pdf(
                    path=str(pdf_path),
                    format="Letter",
                    margin={"top": "0.5in", "bottom": "0.5in", "left": "0.55in", "right": "0.55in"},
                    print_background=False,
                )
                browser.close()
            logger.info("Generated ATS resume PDF via Chromium fallback: %s", pdf_path)
            return pdf_path
        except Exception as pw_err:
            raise RuntimeError(
                f"Failed to render PDF via both WeasyPrint and Playwright Chromium. "
                f"HTML saved at {html_path}. Error: {pw_err}"
            ) from pw_err
