"""Multi-source job ingestion: Greenhouse, Lever, Workday, Indeed, LinkedIn, and URL queue."""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlparse

import httpx

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore[assignment]

from core.config import AppConfig, load_app_config, resolve_path
from core.models import JobPosting, PortalType

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, application/xml;q=0.9, */*;q=0.8",
}


def detect_portal(url: str) -> PortalType:
    host = urlparse(url).netloc.lower()
    if "greenhouse.io" in host:
        return PortalType.GREENHOUSE
    if "lever.co" in host:
        return PortalType.LEVER
    if "myworkdayjobs.com" in host or "workday.com" in host:
        return PortalType.WORKDAY
    if "linkedin.com" in host:
        return PortalType.LINKEDIN
    if "indeed.com" in host:
        return PortalType.INDEED
    if "ashbyhq.com" in host:
        return PortalType.ASHBY
    if "smartrecruiters.com" in host:
        return PortalType.SMARTRECRUITERS
    if "workable.com" in host:
        return PortalType.WORKABLE
    if "bamboohr.com" in host:
        return PortalType.BAMBOOHR
    if "remoteok.com" in host:
        return PortalType.REMOTEOK
    if "remotive.com" in host:
        return PortalType.REMOTIVE
    if "weworkremotely.com" in host:
        return PortalType.WEWORKREMOTELY
    if "wellfound.com" in host or "angel.co" in host:
        return PortalType.WELLFOUND
    if "glassdoor.com" in host:
        return PortalType.GLASSDOOR
    return PortalType.GENERIC


def _html_to_text(html_fragment: str) -> str:
    if not html_fragment:
        return ""
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html_fragment, "html.parser")
        text = soup.get_text(separator="\n")
    else:
        text = unescape(re.sub(r"<[^>]+>", "\n", html_fragment))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


class JobDiscoveryService:
    """Fetches normalized JobPostings across configured portals and local URL queue."""

    def __init__(self, config: AppConfig | None = None, timeout: float = 15.0) -> None:
        self.config = config or load_app_config()
        self.timeout = timeout

    def scan_all(self, max_jobs: int | None = None) -> list[JobPosting]:
        """Poll all enabled job sources up to max_jobs_per_scan."""
        limit = max_jobs or self.config.discovery.max_jobs_per_scan
        enabled = {s.lower() for s in self.config.discovery.enabled_sources}
        collected: list[JobPosting] = []

        if "url_queue" in enabled:
            collected.extend(self.fetch_url_queue())
        if "greenhouse" in enabled:
            for board in self.config.discovery.greenhouse_boards:
                collected.extend(self.fetch_greenhouse_board(board))
        if "lever" in enabled:
            for company in self.config.discovery.lever_companies:
                collected.extend(self.fetch_lever_company(company))
        if "ashby" in enabled:
            for board in self.config.discovery.ashby_boards:
                collected.extend(self.fetch_ashby_board(board))
        if "smartrecruiters" in enabled:
            for company in self.config.discovery.smartrecruiters_companies:
                collected.extend(self.fetch_smartrecruiters_company(company))
        if "workable" in enabled:
            for account in self.config.discovery.workable_accounts:
                collected.extend(self.fetch_workable_account(account))
        if "bamboohr" in enabled:
            for sub in self.config.discovery.bamboohr_subdomains:
                collected.extend(self.fetch_bamboohr_board(sub))
        if "workday" in enabled:
            for tenant in self.config.discovery.workday_tenants:
                collected.extend(
                    self.fetch_workday_tenant(
                        company=tenant.get("company", "WorkdayEmployer"),
                        career_url=tenant.get("url", ""),
                    )
                )
        if "remoteok" in enabled:
            collected.extend(self.fetch_remoteok(self.config.discovery.remoteok_tags))
        if "remotive" in enabled:
            for q_str in self.config.discovery.remotive_queries:
                collected.extend(self.fetch_remotive(q_str))
        if "weworkremotely" in enabled:
            for feed_url in self.config.discovery.weworkremotely_feeds:
                collected.extend(self.fetch_weworkremotely_rss(feed_url))
        if "indeed" in enabled:
            for q in self.config.discovery.indeed_rss_queries:
                collected.extend(
                    self.fetch_indeed_rss(
                        query=q.get("query", ""),
                        location=q.get("location", "Remote"),
                    )
                )
        if "linkedin" in enabled:
            for search_url in self.config.discovery.linkedin_search_urls:
                collected.extend(self.fetch_linkedin_search(search_url))

        return collected[:limit]

    def fetch_url_queue(self, queue_path: str | Path | None = None) -> list[JobPosting]:
        """Read queued URLs/objects from data/url_queue.json and hydrate details."""
        target = resolve_path(queue_path or self.config.paths.url_queue)
        if not target.exists():
            return []
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse URL queue %s: %s", target, exc)
            return []

        items = raw if isinstance(raw, list) else raw.get("jobs", [])
        jobs: list[JobPosting] = []
        for entry in items:
            if isinstance(entry, dict) and entry.get("keep", True) is False:
                continue
            if isinstance(entry, str):
                job = self.fetch_job_from_url(entry)
                if job:
                    jobs.append(job)
            elif isinstance(entry, dict) and entry.get("url"):
                if entry.get("description") and entry.get("title") and entry.get("company"):
                    jobs.append(
                        JobPosting(
                            url=entry["url"],
                            title=entry["title"],
                            company=entry["company"],
                            location=entry.get("location", "Remote"),
                            description=entry["description"],
                            portal=detect_portal(entry["url"]),
                            requisition_id=entry.get("requisition_id"),
                        )
                    )
                else:
                    job = self.fetch_job_from_url(
                        entry["url"],
                        fallback_title=entry.get("title"),
                        fallback_company=entry.get("company"),
                    )
                    if job:
                        jobs.append(job)
        return jobs

    def fetch_job_from_url(
        self,
        url: str,
        *,
        fallback_title: str | None = None,
        fallback_company: str | None = None,
    ) -> JobPosting | None:
        """Fetch and parse a single job URL across Greenhouse, Lever, Workday, LinkedIn, Indeed."""
        portal = detect_portal(url)
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, follow_redirects=True, timeout=self.timeout)
            resp.raise_for_status()
            if BeautifulSoup is not None:
                soup = BeautifulSoup(resp.text, "html.parser")
                title_tag = soup.find("h1") or soup.find("title")
                title = (
                    fallback_title
                    or (title_tag.get_text(strip=True) if title_tag else "Software Engineer")
                )
                main = soup.find("main") or soup.find("article") or soup.body
                description = _html_to_text(str(main)) if main else _html_to_text(resp.text)
            else:
                m_title = re.search(r"<(?:h1|title)[^>]*>(.*?)</(?:h1|title)>", resp.text, re.I | re.S)
                title = fallback_title or (_html_to_text(m_title.group(1)) if m_title else "Software Engineer")
                description = _html_to_text(resp.text)
            company = fallback_company or self._infer_company_from_url(url)
            req_match = re.search(r"(?:req(?:uisition)?[_\-\s#:]*id[:\s]*)([A-Z0-9\-]+)", description, re.I)
            return JobPosting(
                url=url,
                title=title[:140],
                company=company,
                description=description[:12000],
                portal=portal,
                requisition_id=req_match.group(1) if req_match else None,
            )
        except Exception as exc:
            logger.warning("Failed to fetch URL %s: %s", url, exc)
            return None

    def fetch_greenhouse_board(self, board_token: str) -> list[JobPosting]:
        url = f"https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("Greenhouse board '%s' fetch failed: %s", board_token, exc)
            return []

        jobs: list[JobPosting] = []
        for item in payload.get("jobs", []):
            jobs.append(
                JobPosting(
                    url=item.get("absolute_url", ""),
                    title=item.get("title", "Unknown Role"),
                    company=board_token.replace("-", " ").title(),
                    location=(item.get("location") or {}).get("name", "Remote"),
                    description=_html_to_text(item.get("content", "")),
                    portal=PortalType.GREENHOUSE,
                    requisition_id=str(item.get("id", "")),
                    posted_at=item.get("updated_at"),
                )
            )
        return jobs

    def fetch_lever_company(self, company_slug: str) -> list[JobPosting]:
        url = f"https://api.lever.co/v0/postings/{company_slug}?mode=json"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            items = resp.json()
        except Exception as exc:
            logger.warning("Lever company '%s' fetch failed: %s", company_slug, exc)
            return []

        jobs: list[JobPosting] = []
        for item in items if isinstance(items, list) else []:
            desc_parts = [item.get("descriptionPlain", "")]
            for lst in item.get("lists", []):
                desc_parts.append(lst.get("text", ""))
                desc_parts.append(_html_to_text(lst.get("content", "")))
            desc_parts.append(item.get("additionalPlain", ""))
            cats = item.get("categories") or {}
            jobs.append(
                JobPosting(
                    url=item.get("hostedUrl", ""),
                    title=item.get("text", "Unknown Role"),
                    company=company_slug.replace("-", " ").title(),
                    location=cats.get("location", "Remote"),
                    description="\n".join(p for p in desc_parts if p),
                    portal=PortalType.LEVER,
                    requisition_id=str(item.get("id", "")),
                )
            )
        return jobs

    def fetch_workday_tenant(self, *, company: str, career_url: str) -> list[JobPosting]:
        """Query Workday CXS JSON endpoint inferred from a Workday career site URL."""
        if not career_url:
            return []
        parsed = urlparse(career_url)
        host = parsed.netloc
        tenant = host.split(".")[0]
        site = parsed.path.strip("/").split("/")[-1] or "External"
        cxs_url = f"{parsed.scheme}://{host}/wday/cxs/{tenant}/{site}/jobs"
        try:
            resp = httpx.post(
                cxs_url,
                headers={**DEFAULT_HEADERS, "Content-Type": "application/json"},
                json={"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": ""},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Workday CXS fetch failed for %s: %s", career_url, exc)
            return []

        jobs: list[JobPosting] = []
        for post in data.get("jobPostings", []):
            ext_path = post.get("externalPath", "")
            full_url = f"{parsed.scheme}://{host}/en-US/{site}{ext_path}"
            req_id = None
            bullet_fields = post.get("bulletFields") or []
            if bullet_fields:
                req_id = str(bullet_fields[0])
            jobs.append(
                JobPosting(
                    url=full_url,
                    title=post.get("title", "Unknown Role"),
                    company=company,
                    location=post.get("locationsText", "Remote"),
                    description=f"{post.get('title', '')} - {post.get('locationsText', '')}",
                    portal=PortalType.WORKDAY,
                    requisition_id=req_id,
                    posted_at=post.get("postedOn"),
                )
            )
        return jobs

    def fetch_indeed_rss(self, *, query: str, location: str = "Remote") -> list[JobPosting]:
        if not query:
            return []
        url = f"https://www.indeed.com/rss?q={quote_plus(query)}&l={quote_plus(location)}"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception as exc:
            logger.warning("Indeed RSS fetch failed for '%s': %s", query, exc)
            return []

        jobs: list[JobPosting] = []
        for item in root.findall("./channel/item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            desc = _html_to_text(item.findtext("description") or "")
            source = (item.findtext("source") or "Indeed Employer").strip()
            jk_match = re.search(r"jk=([a-zA-Z0-9]+)", link)
            if link and title:
                jobs.append(
                    JobPosting(
                        url=link,
                        title=title,
                        company=source,
                        location=location,
                        description=desc,
                        portal=PortalType.INDEED,
                        requisition_id=jk_match.group(1) if jk_match else None,
                    )
                )
        return jobs

    def fetch_linkedin_search(self, search_url: str) -> list[JobPosting]:
        if not search_url or BeautifulSoup is None:
            if BeautifulSoup is None:
                logger.warning("beautifulsoup4 is required to parse LinkedIn HTML search cards.")
            return []
        try:
            resp = httpx.get(search_url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
        except Exception as exc:
            logger.warning("LinkedIn search fetch failed for %s: %s", search_url, exc)
            return []

        jobs: list[JobPosting] = []
        for card in soup.select("li, div.base-card"):
            link_el = card.select_one("a.base-card__full-link, a[href*='/jobs/view/']")
            title_el = card.select_one("h3.base-search-card__title, h3")
            comp_el = card.select_one("h4.base-search-card__subtitle, h4")
            loc_el = card.select_one("span.job-search-card__location")
            if not link_el or not title_el:
                continue
            href = str(link_el.get("href", "")).strip()
            job_id_match = re.search(r"/jobs/view/(\d+)", href)
            jobs.append(
                JobPosting(
                    url=href,
                    title=title_el.get_text(strip=True),
                    company=comp_el.get_text(strip=True) if comp_el else "LinkedIn Employer",
                    location=loc_el.get_text(strip=True) if loc_el else "Remote",
                    description=title_el.get_text(strip=True),
                    portal=PortalType.LINKEDIN,
                    requisition_id=job_id_match.group(1) if job_id_match else None,
                )
            )
        return jobs

    def fetch_ashby_board(self, board_name: str) -> list[JobPosting]:
        """Fetch open roles from Ashby's public posting JSON API."""
        if not board_name:
            return []
        url = f"https://api.ashbyhq.com/posting-api/job-board/{board_name}?includeCompensation=true"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("Ashby board '%s' fetch failed: %s", board_name, exc)
            return []

        jobs: list[JobPosting] = []
        for item in payload.get("jobs", []):
            desc = item.get("descriptionPlain") or _html_to_text(item.get("descriptionHtml", ""))
            loc = item.get("location") or ("Remote" if item.get("isRemote") else "On-site")
            jobs.append(
                JobPosting(
                    url=item.get("jobUrl") or item.get("applyUrl", ""),
                    title=item.get("title", "Unknown Role"),
                    company=board_name.replace("-", " ").title(),
                    location=loc,
                    description=desc,
                    portal=PortalType.ASHBY,
                    requisition_id=str(item.get("id", "")) or None,
                    posted_at=item.get("publishedAt"),
                )
            )
        return jobs

    def fetch_smartrecruiters_company(self, company_id: str) -> list[JobPosting]:
        """Fetch open roles from SmartRecruiters public postings API."""
        if not company_id:
            return []
        url = f"https://api.smartrecruiters.com/v1/companies/{company_id}/postings?limit=25"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("SmartRecruiters '%s' fetch failed: %s", company_id, exc)
            return []

        jobs: list[JobPosting] = []
        for item in payload.get("content", []):
            posting_id = str(item.get("id", ""))
            loc_obj = item.get("location") or {}
            loc_parts = [loc_obj.get("city", ""), loc_obj.get("country", "")]
            location = ", ".join(p for p in loc_parts if p) or (
                "Remote" if loc_obj.get("remote") else "On-site"
            )
            posting_url = f"https://jobs.smartrecruiters.com/{company_id}/{posting_id}"
            company_name = (item.get("company") or {}).get("name") or company_id.title()
            desc = f"{item.get('name', '')} - {location}"
            ref_url = item.get("ref")
            if ref_url:
                try:
                    detail = httpx.get(ref_url, headers=DEFAULT_HEADERS, timeout=self.timeout).json()
                    sections = (detail.get("jobAd") or {}).get("sections") or {}
                    parts = [
                        _html_to_text((sec or {}).get("text", ""))
                        for sec in sections.values()
                        if isinstance(sec, dict)
                    ]
                    if parts:
                        desc = "\n".join(p for p in parts if p)
                except Exception:
                    pass
            jobs.append(
                JobPosting(
                    url=posting_url,
                    title=item.get("name", "Unknown Role"),
                    company=company_name,
                    location=location,
                    description=desc,
                    portal=PortalType.SMARTRECRUITERS,
                    requisition_id=posting_id or None,
                    posted_at=item.get("releasedDate"),
                )
            )
        return jobs

    def fetch_workable_account(self, account_slug: str) -> list[JobPosting]:
        """Fetch open roles from Workable's public widget JSON API."""
        if not account_slug:
            return []
        url = f"https://apply.workable.com/api/v1/widget/accounts/{account_slug}"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("Workable account '%s' fetch failed: %s", account_slug, exc)
            return []

        jobs: list[JobPosting] = []
        for item in payload.get("jobs", []):
            loc_parts = [item.get("city", ""), item.get("country", "")]
            location = "Remote" if item.get("telecommuting") else (
                ", ".join(p for p in loc_parts if p) or "On-site"
            )
            jobs.append(
                JobPosting(
                    url=item.get("url") or item.get("shortlink", ""),
                    title=item.get("title", "Unknown Role"),
                    company=account_slug.replace("-", " ").title(),
                    location=location,
                    description=_html_to_text(item.get("description", "")) or item.get("title", ""),
                    portal=PortalType.WORKABLE,
                    requisition_id=str(item.get("shortcode", "")) or None,
                    posted_at=item.get("published_on"),
                )
            )
        return jobs

    def fetch_bamboohr_board(self, subdomain: str) -> list[JobPosting]:
        """Fetch open roles from BambooHR's public careers JSON endpoint."""
        if not subdomain:
            return []
        url = f"https://{subdomain}.bamboohr.com/careers/list"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("BambooHR '%s' fetch failed: %s", subdomain, exc)
            return []

        jobs: list[JobPosting] = []
        for item in payload.get("result", []):
            job_id = str(item.get("id", ""))
            loc = item.get("location") or {}
            loc_str = ", ".join(p for p in (loc.get("city", ""), loc.get("state", "")) if p) or (
                "Remote" if item.get("isRemote") else "On-site"
            )
            jobs.append(
                JobPosting(
                    url=f"https://{subdomain}.bamboohr.com/careers/{job_id}",
                    title=item.get("jobOpeningName", "Unknown Role"),
                    company=subdomain.replace("-", " ").title(),
                    location=loc_str,
                    description=f"{item.get('jobOpeningName', '')} ({item.get('departmentLabel', '')})",
                    portal=PortalType.BAMBOOHR,
                    requisition_id=job_id or None,
                )
            )
        return jobs

    def fetch_remoteok(self, tags: list[str] | None = None) -> list[JobPosting]:
        """Fetch remote jobs from RemoteOK's public JSON API."""
        url = "https://remoteok.com/api"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            items = resp.json()
        except Exception as exc:
            logger.warning("RemoteOK fetch failed: %s", exc)
            return []

        tag_filter = {t.lower() for t in (tags or []) if t}
        jobs: list[JobPosting] = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or not item.get("position"):
                continue
            item_tags = {str(t).lower() for t in item.get("tags", [])}
            if tag_filter and not (tag_filter & item_tags):
                continue
            jobs.append(
                JobPosting(
                    url=item.get("apply_url") or item.get("url", ""),
                    title=item.get("position", ""),
                    company=item.get("company", "RemoteOK Employer"),
                    location=item.get("location") or "Remote",
                    description=_html_to_text(item.get("description", "")),
                    portal=PortalType.REMOTEOK,
                    requisition_id=str(item.get("id", "")) or None,
                    salary_min=item.get("salary_min") or None,
                    salary_max=item.get("salary_max") or None,
                    posted_at=item.get("date"),
                )
            )
        return jobs

    def fetch_remotive(self, search: str = "") -> list[JobPosting]:
        """Fetch remote jobs from Remotive's public JSON API."""
        query = f"?search={quote_plus(search)}" if search else ""
        url = f"https://remotive.com/api/remote-jobs{query}"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("Remotive fetch failed for '%s': %s", search, exc)
            return []

        jobs: list[JobPosting] = []
        for item in payload.get("jobs", []):
            jobs.append(
                JobPosting(
                    url=item.get("url", ""),
                    title=item.get("title", ""),
                    company=item.get("company_name", "Remotive Employer"),
                    location=item.get("candidate_required_location") or "Remote",
                    description=_html_to_text(item.get("description", "")),
                    portal=PortalType.REMOTIVE,
                    requisition_id=str(item.get("id", "")) or None,
                    posted_at=item.get("publication_date"),
                )
            )
        return jobs

    def fetch_weworkremotely_rss(self, feed_url: str) -> list[JobPosting]:
        """Fetch remote jobs from a WeWorkRemotely RSS feed."""
        if not feed_url:
            return []
        try:
            resp = httpx.get(feed_url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception as exc:
            logger.warning("WeWorkRemotely RSS fetch failed for %s: %s", feed_url, exc)
            return []

        jobs: list[JobPosting] = []
        for item in root.findall("./channel/item"):
            raw_title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            desc = _html_to_text(item.findtext("description") or "")
            if ":" in raw_title:
                company, title = [part.strip() for part in raw_title.split(":", 1)]
            else:
                company, title = "WeWorkRemotely Employer", raw_title
            if link and title:
                jobs.append(
                    JobPosting(
                        url=link,
                        title=title,
                        company=company,
                        location=(item.findtext("region") or "Remote").strip(),
                        description=desc,
                        portal=PortalType.WEWORKREMOTELY,
                        posted_at=item.findtext("pubDate"),
                    )
                )
        return jobs

    @staticmethod
    def _infer_company_from_url(url: str) -> str:
        parsed = urlparse(url)
        parts = [p for p in parsed.path.split("/") if p]
        if any(d in parsed.netloc for d in ("greenhouse.io", "lever.co", "ashbyhq.com", "smartrecruiters.com", "workable.com")) and parts:
            return parts[0].replace("-", " ").title()
        if "myworkdayjobs.com" in parsed.netloc or "bamboohr.com" in parsed.netloc:
            return parsed.netloc.split(".")[0].replace("-", " ").title()
        return parsed.netloc.replace("www.", "").split(".")[0].title()
