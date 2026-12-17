"""Multi-profile workspace manager providing strict isolation per profile."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import yaml

from core.config import ROOT_DIR

REGISTRY_REL_PATH = Path("profiles/registry.json")


def slugify_profile(name: str) -> str:
    """Normalize a user-supplied profile name into a safe filesystem slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", (name or "").strip().lower()).strip("-_")
    return cleaned or "default"


class ProfileManager:
    """
    Manages isolated ApplyForge profiles (`default` maps to root workspace directories;
    custom profiles reside under `profiles/<slug>/` with separate resumes, filters,
    settings/toggles, SQLite database, URL queue, Chrome profile, outputs, and keyring vault).
    """

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = (root_dir or ROOT_DIR).resolve()
        self.profiles_dir = self.root_dir / "profiles"
        self.registry_path = self.root_dir / REGISTRY_REL_PATH

    def _read_registry(self) -> dict[str, Any]:
        default_state: dict[str, Any] = {
            "active_profile": "default",
            "profiles": {
                "default": {
                    "slug": "default",
                    "name": "Default Profile",
                    "created_at": "",
                }
            },
        }
        if not self.registry_path.exists():
            return default_state
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return default_state
            profiles = data.get("profiles") or {}
            if "default" not in profiles:
                profiles["default"] = default_state["profiles"]["default"]
            active = str(data.get("active_profile") or "default")
            if active not in profiles:
                active = "default"
            return {"active_profile": active, "profiles": profiles}
        except Exception:
            return default_state

    def _write_registry(self, data: dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def get_active_profile_id(self, override: str | None = None) -> str:
        """Return explicit override, APPLYFORGE_PROFILE env override, or persisted active profile."""
        if override:
            cand = slugify_profile(override)
            reg = self._read_registry()
            if cand in reg["profiles"]:
                return cand
        env_prof = os.getenv("APPLYFORGE_PROFILE", "").strip()
        if env_prof:
            cand = slugify_profile(env_prof)
            reg = self._read_registry()
            if cand in reg["profiles"]:
                return cand
        return self._read_registry()["active_profile"]

    def get_profile_paths(self, profile_id: str) -> dict[str, Path]:
        """Return absolute paths for every isolated resource of `profile_id`."""
        slug = slugify_profile(profile_id)
        base = self.root_dir if slug == "default" else (self.profiles_dir / slug)
        return {
            "base_dir": base,
            "settings_config": base / "config" / "settings.yaml",
            "filters_config": base / "config" / "filters.yaml",
            "canonical_resume": base / "profile" / "canonical_resume.yaml",
            "database": base / "data" / "applied_jobs.db",
            "url_queue": base / "data" / "url_queue.json",
            "scanned_jobs": base / "data" / "scanned_jobs.json",
            "chrome_profile": base / "data" / "chrome_profile",
            "accounts_metadata": base / "credentials" / "accounts.json",
            "google_service_account": base / "credentials" / "google_service_account.json",
            "google_oauth_client": base / "credentials" / "google_oauth_client.json",
            "google_oauth_token": base / "credentials" / "google_oauth_token.json",
            "resumes_output_dir": base / "output" / "resumes",
            "outreach_output_dir": base / "output" / "outreach",
            "screenshots_dir": base / "output" / "screenshots",
            "csv_fallback_path": base / "output" / "applications.csv",
        }

    def list_profiles(self) -> dict[str, Any]:
        reg = self._read_registry()
        active = self.get_active_profile_id()
        items: list[dict[str, Any]] = []
        for slug, meta in reg["profiles"].items():
            paths = self.get_profile_paths(slug)
            items.append(
                {
                    "slug": slug,
                    "name": str(meta.get("name", slug)),
                    "created_at": str(meta.get("created_at", "")),
                    "active": slug == active,
                    "base_dir": str(paths["base_dir"]),
                }
            )
        return {"active_profile": active, "profiles": items}

    def create_profile(
        self,
        *,
        name: str,
        clone_from: str | None = None,
        full_name: str = "",
        email: str = "",
        activate: bool = True,
    ) -> dict[str, Any]:
        """Create a fully isolated profile workspace under `profiles/<slug>/`."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Profile name cannot be empty.")
        slug = slugify_profile(clean_name)
        if slug == "default":
            raise ValueError("'default' is reserved for the primary workspace profile.")

        reg = self._read_registry()
        if slug in reg["profiles"]:
            raise ValueError(f"Profile '{slug}' already exists.")

        src_slug = slugify_profile(clone_from) if clone_from else "default"
        if src_slug not in reg["profiles"]:
            src_slug = "default"
        src_paths = self.get_profile_paths(src_slug)
        dst_paths = self.get_profile_paths(slug)

        for d in (
            dst_paths["settings_config"].parent,
            dst_paths["canonical_resume"].parent,
            dst_paths["database"].parent,
            dst_paths["chrome_profile"],
            dst_paths["accounts_metadata"].parent,
            dst_paths["resumes_output_dir"],
            dst_paths["outreach_output_dir"],
            dst_paths["screenshots_dir"],
        ):
            d.mkdir(parents=True, exist_ok=True)

        # Copy settings & filters and re-anchor paths inside this profile directory
        settings_raw: dict[str, Any] = {}
        if src_paths["settings_config"].exists():
            settings_raw = yaml.safe_load(src_paths["settings_config"].read_text(encoding="utf-8")) or {}
        if isinstance(settings_raw, dict):
            rel_prefix = f"profiles/{slug}"
            p_sec = settings_raw.setdefault("paths", {})
            p_sec["canonical_resume"] = f"{rel_prefix}/profile/canonical_resume.yaml"
            p_sec["filters_config"] = f"{rel_prefix}/config/filters.yaml"
            p_sec["database"] = f"{rel_prefix}/data/applied_jobs.db"
            p_sec["url_queue"] = f"{rel_prefix}/data/url_queue.json"
            p_sec["resumes_output_dir"] = f"{rel_prefix}/output/resumes"
            p_sec["outreach_output_dir"] = f"{rel_prefix}/output/outreach"
            p_sec["screenshots_dir"] = f"{rel_prefix}/output/screenshots"
            p_sec["csv_fallback_path"] = f"{rel_prefix}/output/applications.csv"
            dst_paths["settings_config"].write_text(
                yaml.safe_dump(settings_raw, sort_keys=False), encoding="utf-8"
            )

        if src_paths["filters_config"].exists():
            shutil.copy2(src_paths["filters_config"], dst_paths["filters_config"])
        else:
            dst_paths["filters_config"].write_text("title_whitelist: []\n", encoding="utf-8")

        # Clone canonical resume only if explicitly cloning; otherwise initialize clean template
        if clone_from and src_paths["canonical_resume"].exists():
            canon_raw = yaml.safe_load(src_paths["canonical_resume"].read_text(encoding="utf-8")) or {}
        else:
            canon_raw = {
                "schema_version": "1.0",
                "personal": {
                    "full_name": full_name.strip() or clean_name,
                    "email": email.strip(),
                    "phone": "",
                    "location": "Remote",
                    "work_authorization": "",
                    "requires_sponsorship": False,
                    "willing_to_relocate": True,
                    "notice_period": "2 weeks",
                },
                "links": {"linkedin": "", "github": "", "portfolio": ""},
                "summary": {
                    "headline": f"{clean_name} Profile",
                    "base_summary": "Update your verified summary, experience, and skills in canonical_resume.yaml.",
                    "voice_guidelines": {"tone": "Direct, metric-driven, pragmatic"},
                },
                "experience": [],
                "education": [],
                "certifications": [],
                "skills": {"core": ["Python"]},
                "projects": [],
                "screening_defaults": {},
            }

        if full_name.strip():
            canon_raw.setdefault("personal", {})["full_name"] = full_name.strip()
        if email.strip():
            canon_raw.setdefault("personal", {})["email"] = email.strip()

        dst_paths["canonical_resume"].write_text(
            yaml.safe_dump(canon_raw, sort_keys=False), encoding="utf-8"
        )
        dst_paths["url_queue"].write_text("[]", encoding="utf-8")
        dst_paths["accounts_metadata"].write_text("{}", encoding="utf-8")

        reg["profiles"][slug] = {
            "slug": slug,
            "name": clean_name,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        if activate:
            reg["active_profile"] = slug
        self._write_registry(reg)
        return self.list_profiles()

    def switch_profile(self, slug: str) -> dict[str, Any]:
        norm = slugify_profile(slug)
        reg = self._read_registry()
        if norm not in reg["profiles"]:
            raise ValueError(f"Profile '{norm}' does not exist.")
        reg["active_profile"] = norm
        self._write_registry(reg)
        return self.list_profiles()

    def delete_profile(self, slug: str) -> dict[str, Any]:
        norm = slugify_profile(slug)
        if norm == "default":
            raise ValueError("Cannot delete the 'default' profile.")
        reg = self._read_registry()
        if norm not in reg["profiles"]:
            raise ValueError(f"Profile '{norm}' does not exist.")
        reg["profiles"].pop(norm, None)
        if reg.get("active_profile") == norm:
            reg["active_profile"] = "default"
        self._write_registry(reg)

        prof_dir = self.profiles_dir / norm
        if prof_dir.exists():
            import gc
            import time

            gc.collect()
            for _ in range(3):
                shutil.rmtree(prof_dir, ignore_errors=True)
                if not prof_dir.exists():
                    break
                gc.collect()
                time.sleep(0.1)
        return self.list_profiles()
