"""Multi-source job ingestion: Greenhouse, Lever, Workday, Indeed, LinkedIn, and URL queue."""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urljoin, urlparse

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


_PORTAL_HOST_RULES: tuple[tuple[tuple[str, ...], PortalType], ...] = (
    (("greenhouse.io",), PortalType.GREENHOUSE),
    (("lever.co",), PortalType.LEVER),
    (("myworkdayjobs.com", "workday.com"), PortalType.WORKDAY),
    (("linkedin.com",), PortalType.LINKEDIN),
    (("indeed.com",), PortalType.INDEED),
    (("ashbyhq.com",), PortalType.ASHBY),
    (("smartrecruiters.com", "smartr.me"), PortalType.SMARTRECRUITERS),
    (("workable.com",), PortalType.WORKABLE),
    (("bamboohr.com",), PortalType.BAMBOOHR),
    (("remoteok.com",), PortalType.REMOTEOK),
    (("remotive.com",), PortalType.REMOTIVE),
    (("weworkremotely.com",), PortalType.WEWORKREMOTELY),
    (("workingnomads.com",), PortalType.WORKINGNOMADS),
    (("careers-page.com",), PortalType.CAREERS_PAGE),
    (("teamtailor.com",), PortalType.TEAMTAILOR),
    (("recruitee.com",), PortalType.RECRUITEE),
    (("pinpointhq.com",), PortalType.PINPOINT),
    (("comeet.com", "comeet.co"), PortalType.COMEET),
    (("rippling.com",), PortalType.RIPPLING),
    (("dover.com",), PortalType.DOVER),
    (("jazz.co", "applytojob.com"), PortalType.JAZZHR),
    (("zohorecruit.",), PortalType.ZOHORECRUIT),
    (("jobs.gem.com", "gem.com"), PortalType.GEM),
    (("oraclecloud.com",), PortalType.ORACLECLOUD),
    (("icims.com",), PortalType.ICIMS),
    (("taleo.net",), PortalType.TALEO),
    (("eightfold.ai",), PortalType.EIGHTFOLD),
    (("phenompeople.com", "phenom"), PortalType.PHENOM),
    (("darwinbox.in", "darwinbox.com"), PortalType.DARWINBOX),
    (("naukri.com",), PortalType.NAUKRI),
    (("instahyre.com",), PortalType.INSTAHYRE),
    (("amazon.jobs",), PortalType.AMAZON_JOBS),
    (("xing.com",), PortalType.XING),
    (("snaphunt.com",), PortalType.SNAPHUNT),
    (("turing.com",), PortalType.TURING),
    (("micro1.ai",), PortalType.MICRO1),
    (("wellfound.com", "angel.co"), PortalType.WELLFOUND),
    (("glassdoor.com",), PortalType.GLASSDOOR),
)


def detect_portal(url: str) -> PortalType:
    host = urlparse(url).netloc.lower()
    for domains, portal in _PORTAL_HOST_RULES:
        if any(dom in host for dom in domains):
            return portal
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
        """Poll all enabled job sources and interleave round-robin up to max_jobs_per_scan."""
        limit = max_jobs or self.config.discovery.max_jobs_per_scan
        enabled = {s.lower() for s in self.config.discovery.enabled_sources}
        buckets: list[list[JobPosting]] = []

        if "url_queue" in enabled:
            buckets.append(self.fetch_url_queue())
        if "greenhouse" in enabled:
            for board in self.config.discovery.greenhouse_boards:
                buckets.append(self.fetch_greenhouse_board(board))
        if "lever" in enabled:
            for company in self.config.discovery.lever_companies:
                buckets.append(self.fetch_lever_company(company))
        if "ashby" in enabled:
            for board in self.config.discovery.ashby_boards:
                buckets.append(self.fetch_ashby_board(board))
        if "smartrecruiters" in enabled:
            for company in self.config.discovery.smartrecruiters_companies:
                buckets.append(self.fetch_smartrecruiters_company(company))
        if "workable" in enabled:
            for account in self.config.discovery.workable_accounts:
                buckets.append(self.fetch_workable_account(account))
        if "bamboohr" in enabled:
            for sub in self.config.discovery.bamboohr_subdomains:
                buckets.append(self.fetch_bamboohr_board(sub))
        if "workday" in enabled:
            for tenant in self.config.discovery.workday_tenants:
                buckets.append(
                    self.fetch_workday_tenant(
                        company=tenant.get("company", "WorkdayEmployer"),
                        career_url=tenant.get("url", ""),
                    )
                )
        if "remoteok" in enabled:
            buckets.append(self.fetch_remoteok(self.config.discovery.remoteok_tags))
        if "remotive" in enabled:
            for q_str in self.config.discovery.remotive_queries:
                buckets.append(self.fetch_remotive(q_str))
        if "weworkremotely" in enabled:
            for feed_url in self.config.discovery.weworkremotely_feeds:
                buckets.append(self.fetch_weworkremotely_rss(feed_url))
        if "workingnomads" in enabled:
            buckets.append(self.fetch_workingnomads(self.config.discovery.workingnomads_keywords))
        if "careers_page" in enabled:
            for page_slug in self.config.discovery.manatal_careers_pages:
                buckets.append(self.fetch_manatal_career_page(page_slug))
        if "teamtailor" in enabled:
            for site in self.config.discovery.teamtailor_sites:
                buckets.append(self.fetch_teamtailor_board(site))
        if "recruitee" in enabled:
            for co in self.config.discovery.recruitee_companies:
                buckets.append(self.fetch_recruitee_company(co))
        if "pinpoint" in enabled:
            for co in self.config.discovery.pinpoint_companies:
                buckets.append(self.fetch_pinpoint_company(co))
        if "comeet" in enabled:
            for item in self.config.discovery.comeet_boards:
                buckets.append(self.fetch_comeet_company(item))
        if "rippling" in enabled:
            for board in self.config.discovery.rippling_boards:
                buckets.append(self.fetch_rippling_board(board))
        if "dover" in enabled:
            for co in self.config.discovery.dover_companies:
                buckets.append(self.fetch_dover_board(co))
        if "jazzhr" in enabled:
            for co in self.config.discovery.jazzhr_companies:
                buckets.append(self.fetch_jazzhr_board(co))
        if "zoho_recruit" in enabled:
            for board_url in self.config.discovery.zoho_recruit_urls:
                buckets.append(self.fetch_zoho_recruit_board(board_url))
        if "gem" in enabled:
            for co in self.config.discovery.gem_companies:
                buckets.append(self.fetch_gem_board(co))
        if "indeed" in enabled:
            for q in self.config.discovery.indeed_rss_queries:
                buckets.append(
                    self.fetch_indeed_rss(
                        query=q.get("query", ""),
                        location=q.get("location", "Remote"),
                    )
                )
        if "linkedin" in enabled:
            for search_url in self.config.discovery.linkedin_search_urls:
                buckets.append(self.fetch_linkedin_search(search_url))

        # Round-robin interleave so large boards (e.g. Anthropic) never starve smaller boards
        non_empty = [b for b in buckets if b]
        collected: list[JobPosting] = []
        max_len = max((len(b) for b in non_empty), default=0)
        for idx in range(max_len):
            for bucket in non_empty:
                if idx < len(bucket):
                    collected.append(bucket[idx])
                    if len(collected) >= limit:
                        return collected
        return collected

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

    def fetch_workingnomads(self, keywords: list[str] | None = None) -> list[JobPosting]:
        """Fetch remote jobs from Working Nomads' public exposed_jobs API."""
        url = "https://www.workingnomads.com/api/exposed_jobs/"
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("Working Nomads fetch failed: %s", exc)
            return []

        if not isinstance(payload, list):
            return []

        kw_lower = [k.lower().strip() for k in (keywords or []) if k and k.strip()]
        jobs: list[JobPosting] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            job_url = str(item.get("url", "")).strip()
            if not title or not job_url:
                continue
            desc = _html_to_text(str(item.get("description", "") or ""))
            category = str(item.get("category_name", "") or "")
            tags = str(item.get("tags", "") or "")
            if kw_lower:
                haystack = f"{title} {category} {tags} {desc}".lower()
                if not any(kw in haystack for kw in kw_lower):
                    continue
            jobs.append(
                JobPosting(
                    url=job_url,
                    title=title,
                    company=str(item.get("company_name") or "Working Nomads Employer"),
                    location=str(item.get("location") or "Remote"),
                    description=desc,
                    portal=PortalType.WORKINGNOMADS,
                    posted_at=item.get("pub_date"),
                )
            )
        return jobs

    def fetch_manatal_career_page(self, slug_or_url: str) -> list[JobPosting]:
        """Fetch jobs from a Manatal (*.careers-page.com) public career page API."""
        raw = (slug_or_url or "").strip()
        if not raw:
            return []
        if "://" in raw:
            parsed = urlparse(raw)
            slug = parsed.netloc.split(".")[0].strip()
        elif ".careers-page.com" in raw:
            slug = raw.split(".")[0].strip()
        else:
            slug = raw.strip("/")
        if not slug:
            return []

        api_url = f"https://api.manatal.com/open/v3/career-page/{slug}/jobs/"
        try:
            resp = httpx.get(api_url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("Manatal career page fetch failed for %s: %s", slug, exc)
            return []

        company_name = slug.replace("-", " ").title()
        jobs: list[JobPosting] = []
        for item in payload.get("results", []):
            if not isinstance(item, dict):
                continue
            title = str(item.get("position_name") or "").strip()
            job_hash = str(item.get("hash") or "").strip()
            if not title:
                continue
            job_url = (
                f"https://{slug}.careers-page.com/jobs/{job_hash}"
                if job_hash
                else f"https://{slug}.careers-page.com/"
            )
            loc_parts = [
                str(item.get(k) or "").strip()
                for k in ("city", "state", "country")
                if item.get(k)
            ]
            location = str(item.get("location_display") or "").strip() or ", ".join(loc_parts)
            if not location:
                location = "Remote" if item.get("is_remote") else "Unspecified"
            req_id = str(item.get("id") or job_hash or "").strip() or None
            jobs.append(
                JobPosting(
                    url=job_url,
                    title=title,
                    company=company_name,
                    location=location,
                    description=_html_to_text(str(item.get("description") or "")),
                    portal=PortalType.CAREERS_PAGE,
                    requisition_id=req_id,
                )
            )
        return jobs

    @staticmethod
    def _normalize_slug_or_url(raw_value: str) -> tuple[str, str]:
        raw = (raw_value or "").strip()
        if not raw:
            return "", ""
        if "://" in raw:
            parsed = urlparse(raw)
            parts = [p for p in parsed.path.split("/") if p]
            if any(h in parsed.netloc for h in ("ats.rippling.com", "app.dover.com", "jobs.gem.com")) and parts:
                slug = parts[1] if len(parts) >= 2 and parts[0] in {"jobs"} else parts[0]
            else:
                slug = parsed.netloc.split(".")[0]
            return slug.strip("/"), raw.rstrip("/")
        return raw.strip("/"), ""

    @staticmethod
    def _extract_jsonld_jobs(
        html_text: str,
        *,
        base_url: str,
        company_fallback: str,
        portal: PortalType,
    ) -> list[JobPosting]:
        """Parse Schema.org JobPosting objects embedded in <script type='application/ld+json'>."""
        if not html_text:
            return []
        blocks = re.findall(
            r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
            html_text,
            re.I | re.S,
        )
        raw_nodes: list[dict[str, Any]] = []
        for blk in blocks:
            try:
                parsed = json.loads(blk.strip())
            except Exception:
                continue
            stack = parsed if isinstance(parsed, list) else [parsed]
            for node in stack:
                if not isinstance(node, dict):
                    continue
                if isinstance(node.get("@graph"), list):
                    raw_nodes.extend(g for g in node["@graph"] if isinstance(g, dict))
                else:
                    raw_nodes.append(node)

        jobs: list[JobPosting] = []
        seen_urls: set[str] = set()
        for node in raw_nodes:
            node_type = str(node.get("@type") or "").lower()
            if "jobposting" not in node_type:
                continue
            title = str(node.get("title") or "").strip()
            raw_url = str(node.get("url") or "").strip() or base_url
            job_url = urljoin(base_url, raw_url)
            if not title or job_url in seen_urls:
                continue
            seen_urls.add(job_url)

            hiring_org = node.get("hiringOrganization")
            company = (
                str(hiring_org.get("name") or "").strip()
                if isinstance(hiring_org, dict)
                else ""
            ) or company_fallback

            loc_val = ""
            job_loc = node.get("jobLocation")
            loc_item = job_loc[0] if isinstance(job_loc, list) and job_loc else job_loc
            if isinstance(loc_item, dict):
                addr = loc_item.get("address") if isinstance(loc_item.get("address"), dict) else {}
                parts = [
                    str(addr.get(k) or "").strip()
                    for k in ("addressLocality", "addressRegion", "addressCountry")
                    if addr.get(k)
                ]
                loc_val = ", ".join(parts)
            if str(node.get("jobLocationType") or "").upper() == "TELECOMMUTE":
                loc_val = f"Remote ({loc_val})" if loc_val else "Remote"

            ident = node.get("identifier")
            req_id = (
                str(ident.get("value") or "").strip()
                if isinstance(ident, dict)
                else str(ident or "").strip()
            ) or None

            jobs.append(
                JobPosting(
                    url=job_url,
                    title=title,
                    company=company,
                    location=loc_val or "Remote",
                    description=_html_to_text(str(node.get("description") or "")),
                    portal=portal,
                    requisition_id=req_id,
                    posted_at=str(node.get("datePosted") or "") or None,
                )
            )
        return jobs

    @staticmethod
    def _extract_anchor_jobs(
        html_text: str,
        *,
        base_url: str,
        href_tokens: tuple[str, ...],
        company: str,
        portal: PortalType,
    ) -> list[JobPosting]:
        """Fallback HTML anchor extractor for public career boards without JSON-LD."""
        if BeautifulSoup is None or not html_text:
            return []
        soup = BeautifulSoup(html_text, "html.parser")
        jobs: list[JobPosting] = []
        seen: set[str] = set()
        for a in soup.find_all("a", href=True):
            href = str(a["href"]).strip()
            if not any(tok in href.lower() for tok in href_tokens):
                continue
            full_url = urljoin(base_url, href)
            title = " ".join(a.get_text(" ", strip=True).split())
            if not title or len(title) < 3 or full_url in seen:
                continue
            seen.add(full_url)
            jobs.append(
                JobPosting(
                    url=full_url,
                    title=title[:140],
                    company=company,
                    location="Remote",
                    description="",
                    portal=portal,
                )
            )
        return jobs

    def fetch_teamtailor_board(self, domain_or_url: str) -> list[JobPosting]:
        """Fetch jobs from Teamtailor's public RSS feed (`https://{company}.teamtailor.com/jobs.rss`)."""
        slug, full_url = self._normalize_slug_or_url(domain_or_url)
        if not slug and not full_url:
            return []
        rss_url = (
            full_url
            if full_url.endswith(".rss")
            else (f"{full_url}/jobs.rss" if full_url else f"https://{slug}.teamtailor.com/jobs.rss")
        )
        try:
            resp = httpx.get(rss_url, headers=DEFAULT_HEADERS, follow_redirects=True, timeout=self.timeout)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception as exc:
            logger.warning("Teamtailor RSS fetch failed for %s: %s", domain_or_url, exc)
            return []

        company_name = slug.replace("-", " ").title() or "Teamtailor Employer"
        jobs: list[JobPosting] = []
        for item in root.findall("./channel/item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not title or not link:
                continue
            desc = _html_to_text(item.findtext("description") or "")
            remote_status = ""
            location = ""
            for child in item:
                tag = child.tag.split("}")[-1].lower()
                txt = (child.text or "").strip()
                if tag == "remotestatus" and txt:
                    remote_status = txt
                elif tag == "location" and txt:
                    location = txt
            if remote_status.lower() in {"fully", "hybrid"}:
                loc_str = f"{remote_status.title()} Remote" + (f" ({location})" if location else "")
            else:
                loc_str = location or "Remote"
            jobs.append(
                JobPosting(
                    url=link,
                    title=title,
                    company=company_name,
                    location=loc_str,
                    description=desc,
                    portal=PortalType.TEAMTAILOR,
                    requisition_id=(item.findtext("guid") or "").strip() or None,
                    posted_at=item.findtext("pubDate"),
                )
            )
        return jobs

    def fetch_recruitee_company(self, company_or_url: str) -> list[JobPosting]:
        """Fetch public jobs from Recruitee's unauthenticated `/api/offers` endpoint."""
        slug, full_url = self._normalize_slug_or_url(company_or_url)
        if not slug:
            return []
        url = (
            f"{full_url}/api/offers"
            if full_url and "/api/offers" not in full_url
            else (full_url or f"https://{slug}.recruitee.com/api/offers")
        )
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("Recruitee fetch failed for %s: %s", company_or_url, exc)
            return []

        company_name = slug.replace("-", " ").title()
        jobs: list[JobPosting] = []
        for item in payload.get("offers", []):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            job_url = str(item.get("careers_url") or item.get("careers_apply_url") or "").strip()
            if not title or not job_url:
                continue
            loc_str = str(item.get("location") or "").strip()
            if item.get("remote") and "remote" not in loc_str.lower():
                loc_str = f"Remote ({loc_str})" if loc_str else "Remote"
            elif item.get("hybrid") and "hybrid" not in loc_str.lower():
                loc_str = f"Hybrid ({loc_str})" if loc_str else "Hybrid"
            desc_parts = [
                _html_to_text(str(item.get("description") or "")),
                _html_to_text(str(item.get("requirements") or "")),
            ]
            jobs.append(
                JobPosting(
                    url=job_url,
                    title=title,
                    company=str(item.get("company_name") or company_name),
                    location=loc_str or "Remote",
                    description="\n\n".join(p for p in desc_parts if p),
                    portal=PortalType.RECRUITEE,
                    requisition_id=str(item.get("id") or "") or None,
                    posted_at=item.get("published_at"),
                )
            )
        return jobs

    def fetch_pinpoint_company(self, company_or_url: str) -> list[JobPosting]:
        """Fetch public jobs from Pinpoint's keyless `/postings.json` endpoint."""
        slug, full_url = self._normalize_slug_or_url(company_or_url)
        if not slug:
            return []
        url = (
            full_url
            if full_url.endswith(".json")
            else (f"{full_url}/postings.json" if full_url else f"https://{slug}.pinpointhq.com/postings.json")
        )
        try:
            resp = httpx.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("Pinpoint fetch failed for %s: %s", company_or_url, exc)
            return []

        rows = payload.get("data", []) if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            return []
        company_name = slug.replace("-", " ").title()
        jobs: list[JobPosting] = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            job_url = str(item.get("url") or "").strip()
            if not title or not job_url:
                continue
            loc_obj = item.get("location") if isinstance(item.get("location"), dict) else {}
            loc_name = str(loc_obj.get("name") or loc_obj.get("city") or "").strip()
            wp = str(item.get("workplace_type_text") or item.get("workplace_type") or "").strip()
            loc_str = f"{wp} - {loc_name}".strip(" -") if wp and loc_name else (wp or loc_name or "Remote")
            desc = "\n\n".join(
                p
                for p in (
                    _html_to_text(str(item.get("description") or "")),
                    _html_to_text(str(item.get("responsibilities") or "")),
                    _html_to_text(str(item.get("skills_knowledge_expertise") or "")),
                )
                if p
            )
            jobs.append(
                JobPosting(
                    url=job_url,
                    title=title,
                    company=company_name,
                    location=loc_str,
                    description=desc,
                    portal=PortalType.PINPOINT,
                    requisition_id=str(item.get("id") or "") or None,
                    salary_min=item.get("compensation_minimum") or None,
                    salary_max=item.get("compensation_maximum") or None,
                )
            )
        return jobs

    def fetch_comeet_company(self, cfg_or_url: str | dict[str, str]) -> list[JobPosting]:
        """Fetch jobs from Comeet Careers API v2 (`uid` + `token`) or a public Comeet career page."""
        if isinstance(cfg_or_url, dict):
            uid = str(cfg_or_url.get("uid") or "").strip()
            token = str(cfg_or_url.get("token") or "").strip()
            company_name = str(cfg_or_url.get("company") or uid or "Comeet Employer").strip()
            if not uid or not token:
                board_url = str(cfg_or_url.get("url") or "").strip()
                if not board_url:
                    return []
                return self._fetch_hosted_career_board(
                    board_url,
                    company_fallback=company_name,
                    portal=PortalType.COMEET,
                    href_tokens=("comeet", "/job", "/position"),
                )
            api_url = f"https://www.comeet.co/careers-api/2.0/company/{uid}/positions?token={quote_plus(token)}&details=true"
            try:
                resp = httpx.get(api_url, headers=DEFAULT_HEADERS, timeout=self.timeout)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                logger.warning("Comeet API fetch failed for %s: %s", uid, exc)
                return []
            if not isinstance(payload, list):
                return []
            jobs: list[JobPosting] = []
            for item in payload:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("name") or "").strip()
                job_url = str(item.get("url_active_page") or item.get("url_comeet_hosted_page") or "").strip()
                if not title or not job_url:
                    continue
                loc_obj = item.get("location") if isinstance(item.get("location"), dict) else {}
                loc_str = str(loc_obj.get("name") or loc_obj.get("city") or "").strip()
                if loc_obj.get("is_remote") and "remote" not in loc_str.lower():
                    loc_str = f"Remote ({loc_str})" if loc_str else "Remote"
                desc_sections = [
                    _html_to_text(str(d.get("value") or ""))
                    for d in item.get("details", [])
                    if isinstance(d, dict)
                ]
                jobs.append(
                    JobPosting(
                        url=job_url,
                        title=title,
                        company=str(item.get("company_name") or company_name),
                        location=loc_str or "Remote",
                        description="\n\n".join(p for p in desc_sections if p),
                        portal=PortalType.COMEET,
                        requisition_id=str(item.get("uid") or "") or None,
                        posted_at=item.get("time_updated"),
                    )
                )
            return jobs

        raw_url = str(cfg_or_url or "").strip()
        if not raw_url:
            return []
        return self._fetch_hosted_career_board(
            raw_url,
            company_fallback=self._infer_company_from_url(raw_url),
            portal=PortalType.COMEET,
            href_tokens=("comeet", "/job", "/position"),
        )

    def _fetch_hosted_career_board(
        self,
        board_url: str,
        *,
        company_fallback: str,
        portal: PortalType,
        href_tokens: tuple[str, ...],
    ) -> list[JobPosting]:
        """Fetch a hosted career page and parse Schema.org JobPosting JSON-LD + anchor fallback."""
        try:
            resp = httpx.get(board_url, headers=DEFAULT_HEADERS, follow_redirects=True, timeout=self.timeout)
            resp.raise_for_status()
        except Exception as exc:
            logger.warning("%s career fetch failed for %s: %s", portal.value, board_url, exc)
            return []

        jobs = self._extract_jsonld_jobs(
            resp.text,
            base_url=board_url,
            company_fallback=company_fallback,
            portal=portal,
        )
        if jobs:
            return jobs
        return self._extract_anchor_jobs(
            resp.text,
            base_url=board_url,
            href_tokens=href_tokens,
            company=company_fallback,
            portal=portal,
        )

    def fetch_rippling_board(self, slug_or_url: str) -> list[JobPosting]:
        """Fetch public jobs from Rippling (`https://ats.rippling.com/{slug}/jobs`)."""
        slug, full_url = self._normalize_slug_or_url(slug_or_url)
        if not slug and not full_url:
            return []
        url = full_url or f"https://ats.rippling.com/{slug}/jobs"
        return self._fetch_hosted_career_board(
            url,
            company_fallback=slug.replace("-", " ").title() or "Rippling Employer",
            portal=PortalType.RIPPLING,
            href_tokens=("/jobs/", "/apply"),
        )

    def fetch_dover_board(self, slug_or_url: str) -> list[JobPosting]:
        """Fetch public jobs from Dover (`https://app.dover.com/jobs/{company}`)."""
        slug, full_url = self._normalize_slug_or_url(slug_or_url)
        if not slug and not full_url:
            return []
        url = full_url or f"https://app.dover.com/jobs/{slug}"
        return self._fetch_hosted_career_board(
            url,
            company_fallback=slug.replace("-", " ").title() or "Dover Employer",
            portal=PortalType.DOVER,
            href_tokens=("/apply/", f"/jobs/{slug}/"),
        )

    def fetch_jazzhr_board(self, subdomain_or_url: str) -> list[JobPosting]:
        """Fetch public jobs from JazzHR XML export (`/feeds/export/jobs/{subdomain}`) with JSON-LD fallback."""
        slug, full_url = self._normalize_slug_or_url(subdomain_or_url)
        if not slug:
            return []
        xml_url = f"https://app.jazz.co/feeds/export/jobs/{slug}"
        company_name = slug.replace("-", " ").title()
        try:
            resp = httpx.get(xml_url, headers=DEFAULT_HEADERS, follow_redirects=True, timeout=self.timeout)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            jobs: list[JobPosting] = []
            for item in root.findall(".//job"):
                title = (item.findtext("title") or "").strip()
                job_url = (item.findtext("url") or "").strip()
                if not title or not job_url:
                    continue
                loc_parts = [
                    (item.findtext(k) or "").strip()
                    for k in ("city", "state", "country")
                    if (item.findtext(k) or "").strip()
                ]
                loc_str = ", ".join(loc_parts) or ("Remote" if (item.findtext("remote") or "").lower() in {"1", "true", "yes"} else "Unspecified")
                jobs.append(
                    JobPosting(
                        url=job_url,
                        title=title,
                        company=company_name,
                        location=loc_str,
                        description=_html_to_text(item.findtext("description") or ""),
                        portal=PortalType.JAZZHR,
                        requisition_id=(item.findtext("id") or "").strip() or None,
                    )
                )
            if jobs:
                return jobs
        except Exception as exc:
            logger.debug("JazzHR XML feed fallback for %s (%s)", slug, exc)

        board_url = full_url or f"https://{slug}.applytojob.com/apply"
        return self._fetch_hosted_career_board(
            board_url,
            company_fallback=company_name,
            portal=PortalType.JAZZHR,
            href_tokens=("/apply/",),
        )

    def fetch_zoho_recruit_board(self, board_url: str) -> list[JobPosting]:
        """Fetch public jobs from a hosted Zoho Recruit careers page via JSON-LD / DOM."""
        raw = (board_url or "").strip()
        if not raw:
            return []
        return self._fetch_hosted_career_board(
            raw,
            company_fallback=self._infer_company_from_url(raw),
            portal=PortalType.ZOHORECRUIT,
            href_tokens=("/jobs/", "careers", "jobid="),
        )

    def fetch_gem_board(self, slug_or_url: str) -> list[JobPosting]:
        """Fetch public jobs from Gem (`https://jobs.gem.com/{company}`)."""
        slug, full_url = self._normalize_slug_or_url(slug_or_url)
        if not slug and not full_url:
            return []
        url = full_url or f"https://jobs.gem.com/{slug}"
        return self._fetch_hosted_career_board(
            url,
            company_fallback=slug.replace("-", " ").title() or "Gem Employer",
            portal=PortalType.GEM,
            href_tokens=(f"/{slug}/", "/am-"),
        )

    @staticmethod
    def _infer_company_from_url(url: str) -> str:
        parsed = urlparse(url)
        parts = [p for p in parsed.path.split("/") if p]
        if any(
            d in parsed.netloc
            for d in ("greenhouse.io", "lever.co", "ashbyhq.com", "smartrecruiters.com", "workable.com", "jobs.gem.com", "ats.rippling.com")
        ) and parts:
            return parts[0].replace("-", " ").title()
        if "app.dover.com" in parsed.netloc and len(parts) >= 2 and parts[0] == "jobs":
            return parts[1].replace("-", " ").title()
        if any(
            d in parsed.netloc
            for d in ("myworkdayjobs.com", "bamboohr.com", "careers-page.com", "recruitee.com", "pinpointhq.com", "teamtailor.com", "applytojob.com")
        ):
            return parsed.netloc.split(".")[0].replace("-", " ").title()
        return parsed.netloc.replace("www.", "").split(".")[0].title()
