"""ApplyForge CLI Entry Point: scan, tailor, apply (--review / --auto-submit), and full pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

try:
    import typer
except ImportError:
    typer = None  # type: ignore[assignment]

try:
    from rich.console import Console
    from rich.table import Table
except ImportError:
    Console = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]

from automation.browser_session import BrowserSessionManager
from automation.portal_adapters import get_adapter_for_portal
from core.ats_scorer import ATSScorer
from core.config import load_app_config, load_canonical_resume, load_filter_rules
from core.job_discovery import JobDiscoveryService
from core.llm_client import OllamaLLMClient
from core.models import ApplicationRecord, ApplicationStatus, JobPosting
from core.outreach_generator import OutreachGenerator
from core.pdf_generator import PDFGenerator
from core.relevance_filter import RelevanceFilter
from core.tailor import ResumeTailor
from tracking.sheets_logger import ApplicationTracker

class _PlainConsole:
    def print(self, msg: object = "") -> None:
        text = str(msg)
        for tag in (
            "[dim]", "[/dim]", "[green]", "[/green]", "[yellow]", "[/yellow]",
            "[cyan]", "[/cyan]", "[red]", "[/red]", "[bold]", "[/bold]",
        ):
            text = text.replace(tag, "")
        print(text)


cli = (
    typer.Typer(
        name="applyforge",
        help="Autonomous, fact-checked job discovery, ATS tailoring, and portal application agent.",
        add_completion=False,
    )
    if typer is not None
    else None
)
console = Console() if Console is not None else _PlainConsole()


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def _run_scan(
    *,
    discovery: JobDiscoveryService,
    relevance: RelevanceFilter,
    tracker: ApplicationTracker,
    canonical,
    url: str | None = None,
    use_llm: bool = True,
) -> list[tuple[JobPosting, float, str]]:
    """Discover jobs, deduplicate in SQLite, run 2-stage relevance filter, and log results."""
    candidates = (
        [discovery.fetch_job_from_url(url)] if url else discovery.scan_all()
    )
    accepted: list[tuple[JobPosting, float, str]] = []
    from core.scanned_store import build_scanned_review_item, upsert_scanned_jobs

    review_entries: list[dict] = []

    for job in candidates:
        if job is None or not job.url:
            continue
        if tracker.is_duplicate(job):
            console.print(f"[dim]Skip duplicate:[/dim] {job.title} @ {job.company}")
            continue

        rel = relevance.evaluate(job=job, canonical=canonical, use_llm=use_llm)
        status = ApplicationStatus.DISCOVERED if rel.accepted else ApplicationStatus.FILTERED_OUT
        note = rel.llm_reasoning if rel.passed_rules else "; ".join(rel.rule_reasons)

        rec = ApplicationRecord(
            url=job.url,
            normalized_url=job.normalized_url,
            requisition_id=job.requisition_id,
            company_role_hash=job.company_role_hash,
            company=job.company,
            title=job.title,
            portal=job.portal.value,
            location=job.location,
            status=status,
            llm_fit_score=rel.llm_score,
            notes=note,
        )
        tracker.upsert_record(rec)
        review_entries.append(
            build_scanned_review_item(
                job=job,
                record=rec,
                passed_rules=rel.passed_rules,
                match_percent=rel.match_percent,
                match_reasons=rel.match_reasons,
            )
        )
        if rel.accepted:
            accepted.append((job, rel.llm_score, note))
            console.print(
                f"[green]ACCEPTED[/green] ({rel.llm_score:.1f}/10) {job.title} @ {job.company}"
            )
        else:
            console.print(
                f"[yellow]FILTERED[/yellow] ({rel.llm_score:.1f}/10) {job.title} @ {job.company} — {note}"
            )

    if review_entries:
        upsert_scanned_jobs(discovery.config.profile_id, review_entries)

    return accepted


def _run_tailor(
    *,
    jobs: list[JobPosting],
    tailor_engine: ResumeTailor,
    pdf_gen: PDFGenerator,
    outreach_gen: OutreachGenerator,
    tracker: ApplicationTracker,
    canonical,
    llm_scores: dict[str, float] | None = None,
) -> list[tuple[JobPosting, Path, float]]:
    """Tailor fact-verified resumes, compile PDFs, draft outreach, and update tracker."""
    results: list[tuple[JobPosting, Path, float]] = []
    scores_map = llm_scores or {}

    for job in jobs:
        tailored, ats_report, fact_check = tailor_engine.tailor_resume(
            job=job, canonical=canonical
        )
        pdf_path = pdf_gen.generate_pdf(
            canonical=canonical,
            tailored=tailored,
            company=job.company,
            role=job.title,
        )
        outreach = outreach_gen.generate(
            job=job,
            canonical=canonical,
            ats_report=ats_report,
            save_to_disk=True,
        )

        tracker.upsert_record(
            ApplicationRecord(
                url=job.url,
                normalized_url=job.normalized_url,
                requisition_id=job.requisition_id,
                company_role_hash=job.company_role_hash,
                company=job.company,
                title=job.title,
                portal=job.portal.value,
                location=job.location,
                status=ApplicationStatus.TAILORED,
                llm_fit_score=scores_map.get(job.normalized_url, 0.0),
                baseline_ats_score=ats_report.baseline_score,
                tailored_ats_score=ats_report.tailored_score,
                pdf_path=str(pdf_path),
                outreach_path=outreach.file_path or "",
                notes=(
                    f"FactCheck={'PASS' if fact_check.passed else 'FALLBACK'}; "
                    f"ATS {ats_report.baseline_score}% -> {ats_report.tailored_score}%"
                ),
            )
        )
        console.print(
            f"[cyan]TAILORED[/cyan] {job.title} @ {job.company} | "
            f"ATS: {ats_report.baseline_score}% -> {ats_report.tailored_score}% | PDF: {pdf_path}"
        )
        results.append((job, pdf_path, ats_report.tailored_score))

    return results


def _run_apply(
    *,
    targets: list[tuple[JobPosting, Path, float]],
    session: BrowserSessionManager,
    tracker: ApplicationTracker,
    canonical,
    llm_client: OllamaLLMClient,
    execution_mode: str,
) -> None:
    """Fill portal forms via persistent Chrome profile under rate-cap & review-each safeguards."""
    if not targets:
        console.print("[yellow]No tailored applications queued for submission.[/yellow]")
        return

    with session.open_persistent_context() as context:
        page = session.new_stealth_page(context)
        for job, pdf_path, ats_score in targets:
            allowed, used, cap = session.can_submit_more_today()
            if not allowed:
                console.print(
                    f"[red]Daily rate cap reached ({used}/{cap}). Stopping apply loop.[/red]"
                )
                break

            auto_submit = session.should_auto_submit(
                portal=job.portal.value,
                tailored_ats_score=ats_score,
                cli_execution_mode=execution_mode,
            )
            adapter = get_adapter_for_portal(
                job.portal,
                session=session,
                canonical=canonical,
                llm_client=llm_client,
            )
            outcome = adapter.fill_application(
                page=page,
                job=job,
                pdf_path=pdf_path,
                auto_submit=auto_submit,
            )

            new_status = (
                ApplicationStatus.SUBMITTED
                if outcome.submitted
                else (
                    ApplicationStatus.READY_FOR_REVIEW
                    if outcome.paused_for_review
                    else ApplicationStatus.FAILED
                )
            )
            tracker.upsert_record(
                ApplicationRecord(
                    url=job.url,
                    normalized_url=job.normalized_url,
                    requisition_id=job.requisition_id,
                    company_role_hash=job.company_role_hash,
                    company=job.company,
                    title=job.title,
                    portal=job.portal.value,
                    location=job.location,
                    status=new_status,
                    tailored_ats_score=ats_score,
                    pdf_path=str(pdf_path),
                    screenshot_path=outcome.screenshot_path,
                    notes=outcome.notes,
                )
            )
            console.print(
                f"[bold]{new_status.value}[/bold] {job.title} @ {job.company} — {outcome.notes}"
            )


def _exit_with_error(code: int) -> None:
    if typer is not None:
        raise typer.Exit(code=code)
    raise SystemExit(code)


def run(
    mode: str = "scan",
    url: Optional[str] = None,
    review: bool = True,
    no_llm_scan: bool = False,
    profile: Optional[str] = None,
) -> None:
    """Run ApplyForge job discovery, ATS tailoring, and portal application workflows."""
    if profile:
        import os

        os.environ["APPLYFORGE_PROFILE"] = profile
    if hasattr(load_app_config, "cache_clear"):
        load_app_config.cache_clear()
    cfg = load_app_config(profile_id=profile)
    _configure_logging(cfg.env.log_level)

    canonical = load_canonical_resume()
    rules = load_filter_rules()
    llm_client = OllamaLLMClient(cfg)
    tracker = ApplicationTracker(cfg)
    discovery = JobDiscoveryService(cfg)
    relevance = RelevanceFilter(config=cfg, rules=rules, llm_client=llm_client)
    ats_scorer = ATSScorer(llm_client)
    tailor_engine = ResumeTailor(config=cfg, llm_client=llm_client, ats_scorer=ats_scorer)
    pdf_gen = PDFGenerator(cfg)
    outreach_gen = OutreachGenerator(config=cfg, llm_client=llm_client)
    session = BrowserSessionManager(config=cfg, tracker=tracker)

    execution_mode = "review-each" if review else "auto-submit"
    norm_mode = mode.strip().lower()

    if norm_mode == "ui":
        from gui import launch_gui

        launch_gui()
        return

    if norm_mode == "bootstrap-chrome":
        console.print(
            f"[cyan]Opening persistent Chrome profile at {session.user_data_dir}.[/cyan]\n"
            "Sign in to LinkedIn, Workday, etc. Close the Chrome window when done to save cookies."
        )
        try:
            with session.open_persistent_context() as ctx:
                page = session.new_stealth_page(ctx)
                try:
                    page.goto("https://www.linkedin.com/login", wait_until="domcontentloaded")
                except Exception as exc:
                    console.print(f"[yellow]Navigation note: {exc}[/yellow]")
                while True:
                    pages = ctx.pages
                    if not pages:
                        break
                    try:
                        pages[0].wait_for_timeout(500)
                    except Exception:
                        break
        except KeyboardInterrupt:
            pass
        console.print("[green]Chrome profile closed and session cookies saved.[/green]")
        return

    if norm_mode == "status":
        records = tracker.list_records()
        if Table is not None:
            table = Table(title="ApplyForge Tracked Applications")
            table.add_column("Company")
            table.add_column("Role")
            table.add_column("Portal")
            table.add_column("Status")
            table.add_column("Fit")
            table.add_column("ATS")
            for r in records[:25]:
                table.add_row(
                    r.company,
                    r.title,
                    r.portal,
                    r.status.value,
                    f"{r.llm_fit_score:.1f}",
                    f"{r.tailored_ats_score:.1f}%",
                )
            console.print(table)
        else:
            for r in records[:25]:
                console.print(
                    f"{r.company} | {r.title} | {r.portal} | {r.status.value} | "
                    f"Fit={r.llm_fit_score:.1f} | ATS={r.tailored_ats_score:.1f}%"
                )
        return

    if norm_mode == "scan":
        _run_scan(
            discovery=discovery,
            relevance=relevance,
            tracker=tracker,
            canonical=canonical,
            url=url,
            use_llm=not no_llm_scan,
        )
        return

    if norm_mode == "tailor":
        if url:
            job = discovery.fetch_job_from_url(url)
            if not job:
                console.print(f"[red]Could not fetch job from {url}[/red]")
                _exit_with_error(1)
            jobs_to_tailor = [job]
            score_map = {}
        else:
            discovered = tracker.list_records(status=ApplicationStatus.DISCOVERED)
            jobs_to_tailor = [
                j
                for r in discovered
                if (j := discovery.fetch_job_from_url(r.url, fallback_title=r.title, fallback_company=r.company))
                is not None
            ]
            score_map = {r.normalized_url: r.llm_fit_score for r in discovered}
        _run_tailor(
            jobs=jobs_to_tailor,
            tailor_engine=tailor_engine,
            pdf_gen=pdf_gen,
            outreach_gen=outreach_gen,
            tracker=tracker,
            canonical=canonical,
            llm_scores=score_map,
        )
        return

    if norm_mode == "apply":
        if url:
            job = discovery.fetch_job_from_url(url)
            if not job:
                console.print(f"[red]Could not fetch job from {url}[/red]")
                _exit_with_error(1)
            tailored_items = _run_tailor(
                jobs=[job],
                tailor_engine=tailor_engine,
                pdf_gen=pdf_gen,
                outreach_gen=outreach_gen,
                tracker=tracker,
                canonical=canonical,
            )
        else:
            tailored_recs = tracker.list_records(status=ApplicationStatus.TAILORED)
            tailored_items = []
            for r in tailored_recs:
                job = JobPosting(
                    url=r.url,
                    title=r.title,
                    company=r.company,
                    location=r.location,
                    portal=r.portal,  # type: ignore[arg-type]
                    requisition_id=r.requisition_id,
                )
                pdf_p = Path(r.pdf_path)
                if pdf_p.exists():
                    tailored_items.append((job, pdf_p, r.tailored_ats_score))

        _run_apply(
            targets=tailored_items,
            session=session,
            tracker=tracker,
            canonical=canonical,
            llm_client=llm_client,
            execution_mode=execution_mode,
        )
        return

    if norm_mode == "full":
        accepted = _run_scan(
            discovery=discovery,
            relevance=relevance,
            tracker=tracker,
            canonical=canonical,
            url=url,
            use_llm=not no_llm_scan,
        )
        jobs = [item[0] for item in accepted]
        score_map = {item[0].normalized_url: item[1] for item in accepted}
        tailored_items = _run_tailor(
            jobs=jobs,
            tailor_engine=tailor_engine,
            pdf_gen=pdf_gen,
            outreach_gen=outreach_gen,
            tracker=tracker,
            canonical=canonical,
            llm_scores=score_map,
        )
        _run_apply(
            targets=tailored_items,
            session=session,
            tracker=tracker,
            canonical=canonical,
            llm_client=llm_client,
            execution_mode=execution_mode,
        )
        return

    console.print(f"[red]Unknown --mode '{mode}'. Choose scan, tailor, apply, full, status, bootstrap-chrome, or ui.[/red]")
    _exit_with_error(2)


if cli is not None:
    @cli.command(name="run")
    def _cli_run(
        mode: str = typer.Option(
            "scan",
            "--mode",
            help="Execution phase: scan | tailor | apply | full | status | bootstrap-chrome | ui",
        ),
        url: Optional[str] = typer.Option(
            None, "--url", help="Target a single direct job URL (Greenhouse, Lever, Workday, LinkedIn, Indeed)."
        ),
        review: bool = typer.Option(
            True,
            "--review/--auto-submit",
            help="Default --review pauses before Submit; --auto-submit enables opt-in submission for whitelisted portals.",
        ),
        no_llm_scan: bool = typer.Option(
            False, "--no-llm-scan", help="Use Stage 1 deterministic filters only during scan."
        ),
        profile: Optional[str] = typer.Option(
            None, "--profile", help="Run using a specific isolated profile slug (default reads active profile)."
        ),
    ) -> None:
        run(mode=mode, url=url, review=review, no_llm_scan=no_llm_scan, profile=profile)


def _argparse_main() -> None:
    parser = argparse.ArgumentParser(
        prog="applyforge",
        description="ApplyForge job discovery, ATS tailoring, and portal application workflows.",
    )
    parser.add_argument(
        "--mode",
        default="scan",
        help="Execution phase: scan | tailor | apply | full | status | bootstrap-chrome | ui",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Target a single direct job URL (Greenhouse, Lever, Workday, LinkedIn, Indeed).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--review", dest="review", action="store_true", default=True)
    group.add_argument("--auto-submit", dest="review", action="store_false")
    parser.add_argument("--no-llm-scan", action="store_true", default=False)
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()
    run(mode=args.mode, url=args.url, review=args.review, no_llm_scan=args.no_llm_scan, profile=args.profile)


if __name__ == "__main__":
    if typer is not None:
        if len(sys.argv) > 1 and sys.argv[1] == "run":
            cli()
        else:
            typer.run(_cli_run)
    else:
        _argparse_main()
