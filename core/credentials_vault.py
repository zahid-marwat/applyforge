"""Secure credential vault backed by Windows Credential Manager (via keyring)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from core.config import load_canonical_resume, resolve_path

logger = logging.getLogger(__name__)

KEYRING_SERVICE = "ApplyForge.Gmail"
GEMINI_KEYRING_SERVICE = "ApplyForge.Gemini"
GEMINI_KEYRING_ACCOUNT = "default"


def is_valid_gmail_app_password(secret: str) -> bool:
    """Return True when `secret` matches Google's 16-letter App Password format."""
    cleaned = "".join((secret or "").split())
    return len(cleaned) == 16 and cleaned.isascii() and cleaned.isalpha()


class CredentialsVault:
    """
    Manages account credentials per profile without storing passwords in project files:
      - LinkedIn / Job Portals: Zero passwords stored; uses per-profile Persistent Chrome Profile.
      - Gmail & Gemini: Namespaced per profile in Windows Credential Manager (`ApplyForge.<profile>.*`).
    """

    def __init__(
        self,
        metadata_path: str | Path = "credentials/accounts.json",
        profile_id: str = "default",
    ) -> None:
        self.profile_id = (profile_id or "default").strip() or "default"
        self.metadata_path = resolve_path(metadata_path)
        self.gmail_service = (
            KEYRING_SERVICE if self.profile_id == "default" else f"ApplyForge.{self.profile_id}.Gmail"
        )
        self.gemini_service = (
            GEMINI_KEYRING_SERVICE
            if self.profile_id == "default"
            else f"ApplyForge.{self.profile_id}.Gemini"
        )

    @staticmethod
    def _get_keyring():
        try:
            import keyring

            return keyring
        except ImportError as exc:
            raise RuntimeError(
                "keyring is not installed. Run: pip install keyring"
            ) from exc

    def _read_metadata(self) -> dict[str, Any]:
        if not self.metadata_path.exists():
            return {}
        try:
            data = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_metadata(self, data: dict[str, Any]) -> None:
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def get_gmail_address(self) -> str:
        meta = self._read_metadata()
        if meta.get("gmail_address"):
            return str(meta["gmail_address"]).strip()
        if self.profile_id == "default":
            env_addr = os.getenv("GMAIL_ADDRESS", "").strip()
            if env_addr:
                return env_addr
        try:
            canonical = load_canonical_resume()
            email = str(canonical.personal.get("email", "")).strip()
            if email:
                return email
        except Exception:
            pass
        return ""

    def save_gmail_app_password(self, gmail_address: str, app_password: str) -> None:
        """Store Gmail App Password in Windows Credential Manager (never on disk)."""
        addr = gmail_address.strip()
        # Google displays 16-char app passwords in 4-char space-separated blocks
        secret = "".join(app_password.split())
        if not addr or "@" not in addr:
            raise ValueError("Provide a valid Gmail address.")
        if not is_valid_gmail_app_password(secret):
            raise ValueError(
                "Expected a 16-letter Google App Password (e.g. 'abcd efgh ijkl mnop'), "
                "not your regular Gmail password. Generate one at https://myaccount.google.com/apppasswords."
            )

        kr = self._get_keyring()
        kr.set_password(self.gmail_service, addr, secret)

        meta = self._read_metadata()
        meta["gmail_address"] = addr
        self._write_metadata(meta)

    def get_gmail_app_password(self, gmail_address: str | None = None) -> str | None:
        addr = (gmail_address or self.get_gmail_address()).strip()
        if not addr:
            return None
        try:
            kr = self._get_keyring()
            secret = kr.get_password(self.gmail_service, addr)
            if secret:
                return secret
        except Exception as exc:
            logger.warning("Credential Manager lookup failed: %s", exc)

        if self.profile_id == "default":
            env_secret = os.getenv("GMAIL_APP_PASSWORD", "").strip()
            return "".join(env_secret.split()) if env_secret else None
        return None

    def delete_gmail_app_password(self, gmail_address: str | None = None) -> bool:
        addr = (gmail_address or self.get_gmail_address()).strip()
        removed = False
        if addr:
            try:
                kr = self._get_keyring()
                kr.delete_password(self.gmail_service, addr)
                removed = True
            except Exception:
                pass
        meta = self._read_metadata()
        if "gmail_address" in meta:
            meta.pop("gmail_address", None)
            self._write_metadata(meta)
        return removed

    def save_gemini_api_key(self, api_key: str) -> None:
        """Store Gemini API key encrypted in Windows Credential Manager (never on disk)."""
        secret = api_key.strip()
        if not secret or len(secret) < 20 or "your-gemini-api-key" in secret.lower():
            raise ValueError("Provide a valid Gemini API key.")
        kr = self._get_keyring()
        kr.set_password(self.gemini_service, GEMINI_KEYRING_ACCOUNT, secret)

    def get_gemini_api_key(self) -> str | None:
        try:
            kr = self._get_keyring()
            secret = kr.get_password(self.gemini_service, GEMINI_KEYRING_ACCOUNT)
            if secret:
                return secret.strip()
        except Exception as exc:
            logger.debug("Gemini Credential Manager lookup failed: %s", exc)
        if self.profile_id == "default":
            env_secret = os.getenv("GEMINI_API_KEY", "").strip()
            if env_secret and "your-gemini-api-key" not in env_secret.lower():
                return env_secret
        return None

    def delete_gemini_api_key(self) -> bool:
        try:
            kr = self._get_keyring()
            kr.delete_password(self.gemini_service, GEMINI_KEYRING_ACCOUNT)
            return True
        except Exception:
            return False

    def status(self) -> dict[str, Any]:
        addr = self.get_gmail_address()
        secret = self.get_gmail_app_password(addr) if addr else None
        has_secret = bool(secret)
        format_ok = is_valid_gmail_app_password(secret or "") if has_secret else False
        has_gemini = bool(self.get_gemini_api_key())
        backend_name = "unavailable"
        try:
            kr = self._get_keyring()
            backend_name = type(kr.get_keyring()).__name__
        except Exception:
            pass
        return {
            "profile_id": self.profile_id,
            "keyring_namespace": self.gmail_service,
            "gmail_address": addr,
            "gmail_configured": has_secret,
            "app_password_format_ok": format_ok,
            "gemini_vault_configured": has_gemini,
            "vault_backend": backend_name,
            "linkedin_auth": "persistent_chrome_profile",
        }
