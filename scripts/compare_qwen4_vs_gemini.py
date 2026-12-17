"""Compare Local Qwen4 (Ollama) vs. Gemini API outreach emails on live vacancies and save a DOCX report (no emails sent)."""

from __future__ import annotations

import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document
from docx.shared import Inches, Pt, RGBColor

from core.ats_scorer import ATSScorer
from core.config import load_app_config, load_canonical_resume, resolve_path
from core.email_sender import DeliverabilityGuard, EmailSendLedger
from core.job_discovery import JobDiscoveryService
from core.llm_client import OllamaLLMClient, discover_local_qwen4_weights
from core.models import JobPosting, OutreachDraft
from core.outreach_generator import OutreachAngle, OutreachGenerator
from core.relevance_filter import RelevanceFilter

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
EXCLUDED_EMAIL_PARTS = ("accommodation", "noreply", "no-reply", "privacy", "accessibility", "name@")


def discover_target_vacancies(limit: int = 5) -> list[tuple[JobPosting, list[str]]]:
    """Fetch live vacancies, prioritizing roles with direct recruiting emails and ML/AI/Python fit."""
    svc = JobDiscoveryService(timeout=12.0)
    rel = RelevanceFilter()

    pool: list[JobPosting] = []
    sources = [
        (svc.fetch_remoteok, ["python", "machine-learning", "ai"]),
        (svc.fetch_remotive, "machine learning"),
        (svc.fetch_remotive, "data"),
        (svc.fetch_remotive, "python"),
        (svc.fetch_weworkremotely_rss, "https://weworkremotely.com/categories/remote-programming-jobs.rss"),
        (svc.fetch_ashby_board, "openai"),
        (svc.fetch_greenhouse_board, "anthropic"),
    ]
    for fn, arg in sources:
        try:
            pool.extend(fn(arg))
        except Exception as exc:
            print(f"[warn] Source {fn.__name__} failed: {exc}")

    seen: set[str] = set()
    ranked: list[tuple[int, JobPosting, list[str]]] = []
    for job in pool:
        if not job.url or job.normalized_url in seen:
            continue
        seen.add(job.normalized_url)

        found_emails = sorted(set(EMAIL_RE.findall(job.description)))
        contact_emails = [
            e for e in found_emails if not any(bad in e.lower() for bad in EXCLUDED_EMAIL_PARTS)
        ]
        rule_ok, _ = rel.apply_rule_filter(job)
        text_low = f"{job.title} {job.description}".lower()
        tech_hits = sum(
            1
            for kw in ("python", "machine learning", "pytorch", "computer vision", "ai", "sql", "data", "security")
            if kw in text_low
        )
        if not contact_emails and not rule_ok:
            continue

        score = (100 if contact_emails else 0) + (25 if rule_ok else 0) + tech_hits
        ranked.append((score, job, contact_emails))

    ranked.sort(key=lambda item: item[0], reverse=True)
    # Pick top email-bearing roles + top rule-accepted ML/AI roles up to `limit`
    selected: list[tuple[JobPosting, list[str]]] = []
    for _s, job, emails in ranked:
        selected.append((job, emails))
        if len(selected) >= limit:
            break
    return selected


def run_model_outreach(
    *,
    routing_mode: str,
    job: JobPosting,
    canonical,
    ats_report,
    angle: str = OutreachAngle.HIRING_MANAGER.value,
) -> tuple[OutreachDraft | None, float, str]:
    """Run OutreachGenerator forced to either local_only (Qwen4 Ollama) or cloud_only (Gemini)."""
    cfg = load_app_config().model_copy(deep=True)
    cfg.llm.routing_mode = routing_mode
    client = OllamaLLMClient(cfg)

    if routing_mode == "local_only":
        if not client._http_endpoint_reachable(cfg.env.local_llm_base_url):
            weights = discover_local_qwen4_weights(cfg.env.local_model_path)
            gap_parts = [
                f"Ollama server not reachable at {cfg.env.local_llm_base_url}",
                f"weights_dir={weights.weights_dir} (complete={weights.is_complete})",
            ]
            if weights.missing_shards:
                gap_parts.append(f"missing_shards={weights.missing_shards}")
            return None, 0.0, "; ".join(gap_parts)

    gen = OutreachGenerator(config=cfg, llm_client=client)
    t0 = time.perf_counter()
    draft = gen._generate_with_humanizer_loop(
        job=job,
        canonical=canonical,
        ats_report=ats_report,
        angle=angle,
        recipient_name="",
        proof_line=OutreachGenerator._select_best_proof(
            job=job, canonical=canonical, ats_report=ats_report
        )[0],
        best_proj=OutreachGenerator._select_best_proof(
            job=job, canonical=canonical, ats_report=ats_report
        )[1],
    )
    elapsed = round(time.perf_counter() - t0, 2)
    if draft is None:
        return None, elapsed, f"{routing_mode} LLM call returned None / failed."
    return draft, elapsed, "OK"


def build_docx_report(results: list[dict], out_path: Path, qwen_gap_note: str) -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    title = doc.add_heading("ApplyForge Outreach Comparison: Local Qwen4 (Ollama) vs. Gemini API", level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(15, 23, 42)

    meta_p = doc.add_paragraph()
    meta_p.add_run(f"Date: {date.today().isoformat()}   |   Candidate: Zahid Ullah Khan   |   Emails Sent: 0 (Dry-Run Drafts Only)")

    if qwen_gap_note:
        warn_p = doc.add_paragraph()
        r = warn_p.add_run(f"Local Qwen4 (Ollama) Status: {qwen_gap_note}")
        r.bold = True
        r.font.color.rgb = RGBColor(180, 83, 9)

    # Summary Table
    doc.add_heading("1. Side-by-Side Summary", level=1)
    table = doc.add_table(rows=1, cols=7)
    table.style = "Table Grid"
    headers = [
        "Company & Role",
        "Contact Email",
        "Baseline ATS",
        "Gemini Score / Words",
        "Gemini Latency",
        "Qwen4 (Ollama) Score / Words",
        "Deliverability Check",
    ]
    for idx, h in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.bold = True

    for row in results:
        cells = table.add_row().cells
        job: JobPosting = row["job"]
        gem: OutreachDraft | None = row["gemini_draft"]
        qwen: OutreachDraft | None = row["qwen_draft"]
        cells[0].text = f"{job.company} — {job.title} ({job.portal.value})"
        cells[1].text = ", ".join(row["emails"]) if row["emails"] else "Direct Portal / Hiring Team"
        cells[2].text = f"{row['ats_baseline']}%"
        cells[3].text = (
            f"{gem.humanity_score}/100 ({gem.word_count}w)" if gem else f"Error: {row['gemini_status']}"
        )
        cells[4].text = f"{row['gemini_sec']}s" if gem else "--"
        cells[5].text = (
            f"{qwen.humanity_score}/100 ({qwen.word_count}w, {row['qwen_sec']}s)"
            if qwen
            else "Unavailable (Ollama offline)"
        )
        cells[6].text = row["deliverability_summary"]

    # Detailed Vacancy Breakdown
    doc.add_heading("2. Detailed Vacancy Drafts (Zero Emails Sent)", level=1)
    for idx, row in enumerate(results, start=1):
        job: JobPosting = row["job"]
        doc.add_heading(f"{idx}. {job.title} @ {job.company}", level=2)

        info = doc.add_paragraph()
        info.add_run("Source: ").bold = True
        info.add_run(f"{job.portal.value}   |   ")
        info.add_run("Location: ").bold = True
        info.add_run(f"{job.location}\n")
        info.add_run("URL: ").bold = True
        info.add_run(f"{job.url}\n")
        info.add_run("Contact Email(s) Found in JD: ").bold = True
        info.add_run(", ".join(row["emails"]) if row["emails"] else "None in JD (use LinkedIn / hiring team lookup)\n")
        if row["emails"]:
            info.add_run("\n")
        info.add_run("Matched ATS Keywords: ").bold = True
        info.add_run(", ".join(row["matched_keywords"][:12]) or "General software/engineering")

        # Gemini Draft
        doc.add_heading("Option A: Gemini API Response", level=3)
        gem: OutreachDraft | None = row["gemini_draft"]
        if gem:
            p = doc.add_paragraph()
            p.add_run(f"Humanity: {gem.humanity_score}/100  |  Words: {gem.word_count}  |  Latency: {row['gemini_sec']}s  |  Flags: {gem.humanity_flags or 'None'}\n").italic = True
            p.add_run("Subject: ").bold = True
            p.add_run(f"{gem.cold_email_subject}\n\n")
            p.add_run(gem.cold_email_body + "\n\n")
            p.add_run("LinkedIn Note: ").bold = True
            p.add_run(gem.linkedin_connection_note)
        else:
            doc.add_paragraph(f"Gemini unavailable: {row['gemini_status']}")

        # Local Qwen4 (Ollama) Draft
        doc.add_heading("Option B: Local Qwen4 (Ollama) Response", level=3)
        qwen: OutreachDraft | None = row["qwen_draft"]
        if qwen:
            p = doc.add_paragraph()
            p.add_run(f"Humanity: {qwen.humanity_score}/100  |  Words: {qwen.word_count}  |  Latency: {row['qwen_sec']}s  |  Flags: {qwen.humanity_flags or 'None'}\n").italic = True
            p.add_run("Subject: ").bold = True
            p.add_run(f"{qwen.cold_email_subject}\n\n")
            p.add_run(qwen.cold_email_body + "\n\n")
            p.add_run("LinkedIn Note: ").bold = True
            p.add_run(qwen.linkedin_connection_note)
        else:
            doc.add_paragraph(f"Local Qwen4 (Ollama) could not run: {row['qwen_status']}")

        # Offline Deterministic Baseline for easy reference
        doc.add_heading("Reference: ApplyForge Offline Humanizer Template", level=3)
        det: OutreachDraft = row["deterministic_draft"]
        p_det = doc.add_paragraph()
        p_det.add_run(f"Humanity: {det.humanity_score}/100  |  Words: {det.word_count}\n").italic = True
        p_det.add_run("Subject: ").bold = True
        p_det.add_run(f"{det.cold_email_subject}\n\n")
        p_det.add_run(det.cold_email_body)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def main() -> None:
    cfg = load_app_config()
    canonical = load_canonical_resume()
    scorer = ATSScorer()
    guard = DeliverabilityGuard(config=cfg, ledger=EmailSendLedger(cfg))

    vacancies = discover_target_vacancies(limit=5)
    print(f"Selected {len(vacancies)} live vacancies for outreach comparison (ZERO emails will be sent).")

    results: list[dict] = []
    qwen_gap_note = ""

    for job, emails in vacancies:
        ats = scorer.evaluate(jd_text=job.description, canonical=canonical, use_llm_extraction=False)

        gem_draft, gem_sec, gem_status = run_model_outreach(
            routing_mode="cloud_only",
            job=job,
            canonical=canonical,
            ats_report=ats,
        )
        qwen_draft, qwen_sec, qwen_status = run_model_outreach(
            routing_mode="local_only",
            job=job,
            canonical=canonical,
            ats_report=ats,
        )
        if qwen_draft is None and not qwen_gap_note:
            qwen_gap_note = qwen_status

        det_draft = OutreachGenerator._deterministic_fallback(
            job=job, canonical=canonical, ats_report=ats, angle=OutreachAngle.HIRING_MANAGER.value
        )

        # Run anti-spam deliverability inspection on the Gemini draft (without sending)
        check_draft = gem_draft or det_draft
        target_email = emails[0] if emails else "hiring@example.com"
        deliv = guard.inspect(
            to_email=target_email,
            subject=check_draft.cold_email_subject,
            body=check_draft.cold_email_body,
            check_mx=False,
            enforce_rate_limits=False,
        )
        deliv_summary = (
            f"Safe (Risk {deliv.risk_score}/100)"
            if deliv.safe
            else f"Blocked: {'; '.join(deliv.blockers)}"
        )

        results.append(
            {
                "job": job,
                "emails": emails,
                "ats_baseline": ats.baseline_score,
                "matched_keywords": ats.matched_keywords,
                "gemini_draft": gem_draft,
                "gemini_sec": gem_sec,
                "gemini_status": gem_status,
                "qwen_draft": qwen_draft,
                "qwen_sec": qwen_sec,
                "qwen_status": qwen_status,
                "deterministic_draft": det_draft,
                "deliverability_summary": deliv_summary,
            }
        )

    out_file = resolve_path(f"output/outreach_comparison_qwen4_vs_gemini_{date.today().isoformat()}.docx")
    build_docx_report(results, out_file, qwen_gap_note)
    print(f"Saved DOCX comparison report -> {out_file}")


if __name__ == "__main__":
    main()
