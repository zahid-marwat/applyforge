"""Portal adapter registry mapping PortalType -> adapter class."""

from __future__ import annotations

from automation.browser_session import BrowserSessionManager
from automation.portal_adapters.ashby import AshbyAdapter
from automation.portal_adapters.bamboohr import BambooHRAdapter
from automation.portal_adapters.base import BasePortalAdapter
from automation.portal_adapters.greenhouse import GreenhouseAdapter
from automation.portal_adapters.indeed import IndeedAdapter
from automation.portal_adapters.lever import LeverAdapter
from automation.portal_adapters.linkedin import LinkedInAdapter
from automation.portal_adapters.smartrecruiters import SmartRecruitersAdapter
from automation.portal_adapters.workable import WorkableAdapter
from automation.portal_adapters.workday import WorkdayAdapter
from core.llm_client import OllamaLLMClient
from core.models import CanonicalResume, PortalType

ADAPTER_MAP: dict[PortalType, type[BasePortalAdapter]] = {
    PortalType.GREENHOUSE: GreenhouseAdapter,
    PortalType.LEVER: LeverAdapter,
    PortalType.WORKDAY: WorkdayAdapter,
    PortalType.LINKEDIN: LinkedInAdapter,
    PortalType.INDEED: IndeedAdapter,
    PortalType.ASHBY: AshbyAdapter,
    PortalType.WORKABLE: WorkableAdapter,
    PortalType.SMARTRECRUITERS: SmartRecruitersAdapter,
    PortalType.BAMBOOHR: BambooHRAdapter,
}


def get_adapter_for_portal(
    portal: PortalType,
    *,
    session: BrowserSessionManager,
    canonical: CanonicalResume,
    llm_client: OllamaLLMClient | None = None,
) -> BasePortalAdapter:
    adapter_cls = ADAPTER_MAP.get(portal, GreenhouseAdapter)
    return adapter_cls(session=session, canonical=canonical, llm_client=llm_client)
