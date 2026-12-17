"""Ollama Hybrid LLM Router: Local Qwen4 via Ollama + Cloud Gemini API + OpenAI-compatible."""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import shutil
import subprocess
import time
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import urlparse

from pydantic import BaseModel, Field, ValidationError

if TYPE_CHECKING:
    from openai import OpenAI

from core.config import AppConfig, load_app_config, resolve_path

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class ModelTier(str, Enum):
    FAST = "fast"           # JD filtering, fit scoring, keyword extraction
    PRECISION = "precision" # Hallucination-free resume tailoring, outreach, Q&A


class LocalWeightsInfo(BaseModel):
    """Discovered local Qwen4 GGUF / Safetensors artifacts under models/qwen4."""

    weights_dir: Path
    format: str = "none"          # gguf | safetensors | none
    primary_file: Path | None = None
    architecture: str = "unknown"
    is_complete: bool = True
    missing_shards: list[str] = Field(default_factory=list)


_SPLIT_GGUF_RE = re.compile(r"^(?P<prefix>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)


def discover_local_qwen4_weights(models_dir: str | Path) -> LocalWeightsInfo:
    """Inspect LOCAL_MODEL_PATH for local Qwen4 GGUF shards or Safetensors checkpoints."""
    target = resolve_path(models_dir)
    if not target.exists():
        return LocalWeightsInfo(weights_dir=target)

    gguf_files = sorted(f for f in target.glob("*.gguf") if "ple" not in f.name.lower())
    if gguf_files:
        split_matches = [(f, _SPLIT_GGUF_RE.match(f.name)) for f in gguf_files]
        split_entries = [(f, m) for f, m in split_matches if m is not None]
        if split_entries:
            first_file, first_match = split_entries[0]
            prefix = first_match.group("prefix")
            total = int(first_match.group("total"))
            expected_names = [
                f"{prefix}-{idx:05d}-of-{total:05d}.gguf" for idx in range(1, total + 1)
            ]
            existing_names = {f.name for f in gguf_files}
            missing = [name for name in expected_names if name not in existing_names]
            shard1 = target / expected_names[0]
            return LocalWeightsInfo(
                weights_dir=target,
                format="gguf",
                primary_file=shard1 if shard1.exists() else first_file,
                architecture="qwen4-gguf-split",
                is_complete=(len(missing) == 0),
                missing_shards=missing,
            )

        return LocalWeightsInfo(
            weights_dir=target,
            format="gguf",
            primary_file=gguf_files[0],
            architecture="qwen4-gguf",
            is_complete=True,
        )

    safetensors = sorted(target.glob("*.safetensors"))
    config_file = target / "config.json"
    if safetensors or config_file.exists():
        arch = "qwen4-hf"
        if config_file.exists():
            try:
                cfg = json.loads(config_file.read_text(encoding="utf-8"))
                archs = cfg.get("architectures") or []
                if archs:
                    arch = str(archs[0])
                elif cfg.get("model_type"):
                    arch = str(cfg["model_type"])
            except Exception:
                pass
        return LocalWeightsInfo(
            weights_dir=target,
            format="safetensors",
            primary_file=safetensors[0] if safetensors else config_file,
            architecture=arch,
            is_complete=True,
        )

    return LocalWeightsInfo(weights_dir=target)


class OllamaLLMClient:
    """
    Model-agnostic LLM client combining:
      - Local Qwen4 via Ollama (`http://127.0.0.1:11434/v1` / `ollama serve`)
      - Cloud Gemini API (native google-genai / OpenAI-compatible with GEMINI_API_KEY)
      - Generic OpenAI-compatible endpoint (LLM_BASE_URL / LLM_API_KEY / LLM_MODEL)
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_app_config()
        self.env = self.config.env
        self._ollama_proc: subprocess.Popen[bytes] | None = None
        self.weights_info = discover_local_qwen4_weights(self.env.local_model_path)

    def _has_gemini_key(self) -> bool:
        key = (self.env.gemini_api_key or "").strip()
        return bool(key) and "your-gemini-api-key" not in key.lower()

    @staticmethod
    def list_ollama_models(base_url: str) -> list[str]:
        """Return installed model tags from Ollama `/api/tags` if reachable."""
        try:
            import httpx

            root = base_url.rstrip("/")
            origin = root[:-3] if root.endswith("/v1") else root
            resp = httpx.get(f"{origin}/api/tags", timeout=0.8)
            if resp.status_code == 200:
                payload = resp.json()
                return [
                    str(m.get("name", "")).strip()
                    for m in payload.get("models", [])
                    if isinstance(m, dict) and m.get("name")
                ]
        except Exception:
            pass
        return []

    @staticmethod
    def _http_endpoint_reachable(base_url: str) -> bool:
        """Probe Ollama (`/api/tags`) or OpenAI-compatible (`/v1/models`) endpoints."""
        try:
            import httpx

            root = base_url.rstrip("/")
            server_origin = root[:-3] if root.endswith("/v1") else root
            for probe in (f"{server_origin}/api/tags", f"{root}/models"):
                try:
                    resp = httpx.get(probe, timeout=0.6)
                    if resp.status_code == 200:
                        body = resp.text.strip().lower()
                        if "models" in body or "data" in body or "object" in body or body.startswith("{"):
                            return True
                except Exception:
                    continue
            return False
        except Exception:
            return False

    def _ollama_bin_available(self) -> str | None:
        configured = (self.env.ollama_bin_path or "ollama").strip()
        if Path(configured).exists():
            return str(Path(configured))
        found = shutil.which(configured)
        if found:
            return found
        if os.name == "nt":
            win_default = Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
            if win_default.exists():
                return str(win_default)
        return None

    def ensure_ollama_running(self) -> bool:
        """Check if Ollama is reachable; if `ollama_auto_start` is True, spawn `ollama serve`."""
        if self._http_endpoint_reachable(self.env.local_llm_base_url):
            return True

        if not self.env.ollama_auto_start:
            return False

        ollama_bin = self._ollama_bin_available()
        if not ollama_bin:
            logger.warning(
                "OLLAMA_AUTO_START is enabled, but Ollama binary '%s' was not found.",
                self.env.ollama_bin_path,
            )
            return False

        parsed = urlparse(self.env.local_llm_base_url)
        host_port = f"{parsed.hostname or '127.0.0.1'}:{parsed.port or self.env.ollama_port or 11434}"
        proc_env = os.environ.copy()
        proc_env["OLLAMA_HOST"] = host_port

        logger.info("Starting local Ollama server (%s serve on %s)...", ollama_bin, host_port)
        self._ollama_proc = subprocess.Popen(
            [ollama_bin, "serve"],
            env=proc_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(self.stop_ollama)

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self._http_endpoint_reachable(self.env.local_llm_base_url):
                return True
            if self._ollama_proc.poll() is not None:
                break
            time.sleep(0.4)
        return False

    def stop_ollama(self) -> None:
        if self._ollama_proc is not None and self._ollama_proc.poll() is None:
            self._ollama_proc.terminate()
            self._ollama_proc = None

    def _is_local_ready(self) -> bool:
        if self._http_endpoint_reachable(self.env.local_llm_base_url):
            return True
        if self.env.ollama_auto_start:
            return self.ensure_ollama_running()
        return False

    def _resolve_route(self, tier: ModelTier, force_cloud: bool = False) -> tuple[str, str]:
        """Select (provider, model_name) according to routing mode & endpoint availability."""
        mode = (self.config.llm.routing_mode or "hybrid").lower()
        tier_cfg = (
            self.config.llm.fast_tier if tier == ModelTier.FAST else self.config.llm.precision_tier
        )

        if force_cloud or mode == "cloud_only":
            if self._has_gemini_key():
                model = (
                    self.env.gemini_fast_model
                    if tier == ModelTier.FAST
                    else self.env.gemini_model
                )
                return ("gemini", model)
            return ("openai_compatible", self.env.llm_model)

        if mode == "local_only":
            return ("local_qwen4", self.env.local_llm_model or tier_cfg.model)

        preferred = tier_cfg.provider
        if preferred == "local_qwen4":
            if self._is_local_ready():
                return ("local_qwen4", self.env.local_llm_model or tier_cfg.model)
            if self._has_gemini_key():
                logger.info(
                    "Local Ollama server unavailable; routing %s tier to Gemini fallback.",
                    tier.value,
                )
                return ("gemini", self.env.gemini_fast_model)
            return ("openai_compatible", self.env.llm_model)

        if preferred == "gemini":
            if self._has_gemini_key():
                return ("gemini", self.env.gemini_model or tier_cfg.model)
            if self._is_local_ready():
                logger.info(
                    "GEMINI_API_KEY not set; routing %s tier to local Qwen4 on Ollama.",
                    tier.value,
                )
                return ("local_qwen4", self.env.local_llm_model or "qwen4:35b-a3b")
            return ("openai_compatible", self.env.llm_model)

        return (preferred, tier_cfg.model)

    def _call_openai_compatible(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        from openai import OpenAI

        client = OpenAI(
            base_url=base_url,
            api_key=api_key or "ollama",
            timeout=self.config.llm.timeout_seconds,
        )
        kwargs: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:
            if json_mode and "response_format" in str(exc).lower():
                kwargs.pop("response_format", None)
                response = client.chat.completions.create(**kwargs)
            else:
                raise

        content = response.choices[0].message.content or ""
        return content.strip()

    def _call_gemini_native(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.env.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=25000,
                retry_options=types.HttpRetryOptions(attempts=2),
            ),
        )
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        return (response.text or "").strip()

    def _dispatch(
        self,
        *,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        if provider == "gemini":
            candidates = []
            for m in (model, self.env.gemini_fast_model, "gemini-3.5-flash-lite"):
                if m and m not in candidates:
                    candidates.append(m)
            last_exc: Exception | None = None
            for cand in candidates:
                try:
                    try:
                        import google.genai  # noqa: F401

                        return self._call_gemini_native(
                            model=cand,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            temperature=temperature,
                            json_mode=json_mode,
                        )
                    except ImportError:
                        return self._call_openai_compatible(
                            base_url=self.env.gemini_base_url,
                            api_key=self.env.gemini_api_key,
                            model=cand,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            temperature=temperature,
                            json_mode=json_mode,
                        )
                except Exception as exc:
                    last_exc = exc
                    err_str = str(exc).upper()
                    if any(
                        code in err_str
                        for code in ("503", "504", "404", "429", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED")
                    ):
                        logger.warning("Gemini model '%s' returned %s; trying fallback model.", cand, exc)
                        continue
                    raise
            if last_exc is not None:
                raise last_exc

        if provider == "local_qwen4":
            if not self._http_endpoint_reachable(self.env.local_llm_base_url):
                self.ensure_ollama_running()
            return self._call_openai_compatible(
                base_url=self.env.local_llm_base_url,
                api_key=self.env.local_llm_api_key or "ollama",
                model=model or self.env.local_llm_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                json_mode=json_mode,
            )

        return self._call_openai_compatible(
            base_url=self.env.llm_base_url,
            api_key=self.env.llm_api_key,
            model=model or self.env.llm_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=json_mode,
        )

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tier: ModelTier = ModelTier.FAST,
        temperature: float | None = None,
        force_cloud: bool = False,
    ) -> str:
        """Execute a text completion using hybrid Ollama/Gemini tier routing."""
        temp = (
            temperature
            if temperature is not None
            else (
                self.config.llm.temperature_fast
                if tier == ModelTier.FAST
                else self.config.llm.temperature_precision
            )
        )
        provider, model = self._resolve_route(tier, force_cloud=force_cloud)
        try:
            return self._dispatch(
                provider=provider,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temp,
                json_mode=False,
            )
        except Exception as exc:
            logger.warning("Primary %s (%s) call failed: %s", provider, model, exc)
            if (
                provider != "gemini"
                and self._has_gemini_key()
                and self.config.llm.routing_mode != "local_only"
            ):
                fallback_model = (
                    self.env.gemini_fast_model
                    if tier == ModelTier.FAST
                    else self.env.gemini_model
                )
                logger.info("Escalating failed %s call to Gemini (%s).", provider, fallback_model)
                return self._dispatch(
                    provider="gemini",
                    model=fallback_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temp,
                    json_mode=False,
                )
            raise

    @staticmethod
    def extract_json_payload(raw_text: str) -> dict[str, Any]:
        """Robustly extract a JSON object from LLM text (handles markdown code fences)."""
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1)
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Expected top-level JSON object.")
        return data

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
        tier: ModelTier = ModelTier.PRECISION,
        temperature: float | None = None,
        max_retries: int | None = None,
        force_cloud: bool = False,
    ) -> T:
        """Enforce structured JSON output validated against a Pydantic schema."""
        retries = max_retries if max_retries is not None else self.config.llm.max_retries
        temp = (
            temperature
            if temperature is not None
            else (
                self.config.llm.temperature_fast
                if tier == ModelTier.FAST
                else self.config.llm.temperature_precision
            )
        )
        schema_hint = json.dumps(schema_model.model_json_schema(), indent=2)
        enforced_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT CONTRACT:\n"
            "Return ONLY a valid JSON object conforming strictly to this JSON Schema:\n"
            f"{schema_hint}"
        )

        last_error = ""
        current_user = user_prompt
        for attempt in range(1, retries + 1):
            escalate = force_cloud or (
                attempt == retries and self.config.llm.routing_mode == "auto_escalate"
            )
            provider, model = self._resolve_route(tier, force_cloud=escalate)
            try:
                raw = self._dispatch(
                    provider=provider,
                    model=model,
                    system_prompt=enforced_system,
                    user_prompt=current_user,
                    temperature=temp,
                    json_mode=True,
                )
                parsed = self.extract_json_payload(raw)
                return schema_model.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = f"Attempt {attempt} validation error: {exc}"
                logger.warning("%s", last_error)
                current_user = (
                    f"{user_prompt}\n\n"
                    f"PREVIOUS RESPONSE FAILED SCHEMA VALIDATION:\n{last_error}\n"
                    "Return ONLY valid JSON matching the exact schema."
                )
            except Exception as exc:
                last_error = f"Attempt {attempt} transport/model error ({provider}/{model}): {exc}"
                logger.warning("%s", last_error)
                if (
                    provider != "gemini"
                    and self._has_gemini_key()
                    and self.config.llm.routing_mode != "local_only"
                ):
                    force_cloud = True

        raise RuntimeError(
            f"Structured JSON generation failed after {retries} attempts. Last error: {last_error}"
        )
