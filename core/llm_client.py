"""Strata Hybrid LLM Router: Local Qwen4 via Strata Engine + Cloud Gemini API + OpenAI-compatible."""

from __future__ import annotations

import atexit
import json
import logging
import re
import shutil
import subprocess
import time
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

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
    """Discovered local Qwen4 / Strata model artifacts under models/qwen4."""

    weights_dir: Path
    format: str = "none"          # strata_pack | gguf | safetensors | none
    primary_file: Path | None = None
    ple_gguf_file: Path | None = None
    strata_profile: Path | None = None
    architecture: str = "unknown"
    is_complete: bool = True
    missing_shards: list[str] = Field(default_factory=list)


_SPLIT_GGUF_RE = re.compile(r"^(?P<prefix>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)


def discover_local_qwen4_weights(models_dir: str | Path) -> LocalWeightsInfo:
    """
    Inspect LOCAL_MODEL_PATH for Strata-compatible Qwen4 artifacts:
      - Strata pack directories / files (*.strata or pack-trunk/ + strata-*.json)
      - Separated PLE engram table (*ple*.gguf)
      - Single or split GGUF weights (*-00001-of-0000N.gguf)
      - Safetensors checkpoints
    """
    target = resolve_path(models_dir)
    if not target.exists():
        return LocalWeightsInfo(weights_dir=target)

    strata_profiles = sorted(target.glob("strata*.json"))
    profile_path = strata_profiles[0] if strata_profiles else None

    ple_candidates = sorted(
        f for f in target.glob("*.gguf") if "ple" in f.name.lower()
    )
    ple_file = ple_candidates[0] if ple_candidates else None

    strata_packs = sorted(target.glob("*.strata")) + [
        d for d in sorted(target.iterdir()) if d.is_dir() and "pack" in d.name.lower()
    ]
    if strata_packs or profile_path is not None:
        return LocalWeightsInfo(
            weights_dir=target,
            format="strata_pack",
            primary_file=strata_packs[0] if strata_packs else profile_path,
            ple_gguf_file=ple_file,
            strata_profile=profile_path,
            architecture="strata-qwen4-pack",
            is_complete=True,
        )

    gguf_files = sorted(
        f for f in target.glob("*.gguf") if "ple" not in f.name.lower()
    )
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
                ple_gguf_file=ple_file,
                strata_profile=profile_path,
                architecture="strata-gguf-split",
                is_complete=(len(missing) == 0),
                missing_shards=missing,
            )

        return LocalWeightsInfo(
            weights_dir=target,
            format="gguf",
            primary_file=gguf_files[0],
            ple_gguf_file=ple_file,
            strata_profile=profile_path,
            architecture="strata-gguf",
            is_complete=True,
        )

    safetensors = sorted(target.glob("*.safetensors"))
    config_file = target / "config.json"
    if safetensors or config_file.exists():
        arch = "strata-hf"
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


class StrataLLMClient:
    """
    Model-agnostic LLM client implementing ApplyForge's Strata Hybrid Architecture:
      - Local Qwen4 via the Strata inference engine (http://127.0.0.1:8080/v1,
        auto-managed `strata serve`, or custom OpenAI-compatible local endpoint)
      - Cloud Gemini API (OpenAI-compatible endpoint with GEMINI_API_KEY)
      - Generic OpenAI-compatible endpoint (LLM_BASE_URL / LLM_API_KEY / LLM_MODEL)
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_app_config()
        self.env = self.config.env
        self._hf_pipeline: tuple[Any, Any] | None = None
        self._strata_proc: subprocess.Popen[bytes] | None = None
        self.weights_info = discover_local_qwen4_weights(self.env.local_model_path)

    def _has_gemini_key(self) -> bool:
        key = (self.env.gemini_api_key or "").strip()
        return bool(key) and "your-gemini-api-key" not in key.lower()

    @staticmethod
    def _http_endpoint_reachable(base_url: str) -> bool:
        """Probe Strata (/health + /v1/models) or OpenAI-compatible (/models) endpoints."""
        try:
            import httpx

            root = base_url.rstrip("/")
            server_origin = root[:-3] if root.endswith("/v1") else root
            for probe in (f"{server_origin}/health", f"{root}/models"):
                try:
                    resp = httpx.get(probe, timeout=0.4)
                    if resp.status_code == 200:
                        body = resp.text.strip().lower()
                        if probe.endswith("/models"):
                            if "data" in body or "object" in body or "models" in body:
                                return True
                        else:
                            if "ok" in body or "status" in body or "healthy" in body or body.startswith("{"):
                                return True
                except Exception:
                    continue
            return False
        except Exception:
            return False

    def _strata_bin_available(self) -> str | None:
        configured = (self.env.strata_bin_path or "strata").strip()
        if Path(configured).exists():
            return str(Path(configured))
        return shutil.which(configured)

    def ensure_strata_running(self) -> bool:
        """
        Check if the local Strata server is reachable; if STRATA_AUTO_START=true and
        weights + Strata CLI/binary are present, launch `strata serve` on demand.
        """
        if self._http_endpoint_reachable(self.env.local_llm_base_url):
            return True

        if not self.env.strata_auto_start:
            return False

        if self.weights_info.format == "none" or not self.weights_info.is_complete:
            if not self.weights_info.is_complete:
                logger.warning(
                    "Cannot auto-start Strata: missing model shard(s): %s",
                    ", ".join(self.weights_info.missing_shards),
                )
            return False

        strata_bin = self._strata_bin_available()
        if not strata_bin:
            logger.warning(
                "STRATA_AUTO_START is enabled, but Strata binary '%s' was not found on PATH.",
                self.env.strata_bin_path,
            )
            return False

        profile = (
            resolve_path(self.env.strata_profile_path)
            if self.env.strata_profile_path
            else self.weights_info.strata_profile
        )
        ple_gguf = (
            resolve_path(self.env.strata_ple_gguf_path)
            if self.env.strata_ple_gguf_path
            else self.weights_info.ple_gguf_file
        )

        cmd = [strata_bin, "serve", "--port", str(self.env.strata_port)]
        if profile and profile.exists():
            cmd.extend(["--profile", str(profile)])
        elif self.weights_info.format == "strata_pack" and self.weights_info.primary_file:
            cmd.extend(["--pack", str(self.weights_info.primary_file)])
        if ple_gguf and ple_gguf.exists():
            cmd.extend(["--ple-gguf", str(ple_gguf)])

        logger.info("Starting local Strata inference server: %s", " ".join(cmd))
        self._strata_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(self.stop_strata)

        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if self._http_endpoint_reachable(self.env.local_llm_base_url):
                return True
            if self._strata_proc.poll() is not None:
                break
            time.sleep(0.5)
        return False

    def stop_strata(self) -> None:
        if self._strata_proc is not None and self._strata_proc.poll() is None:
            self._strata_proc.terminate()
            self._strata_proc = None

    def _is_local_ready(self) -> bool:
        backend = self.env.local_llm_backend.lower()
        weights_ok = self.weights_info.format != "none" and self.weights_info.is_complete
        if self.weights_info.format != "none" and not self.weights_info.is_complete:
            logger.warning(
                "Incomplete split GGUF weights in %s; missing shard(s): %s",
                self.weights_info.weights_dir,
                ", ".join(self.weights_info.missing_shards),
            )

        if backend == "strata_hf":
            return weights_ok and self.weights_info.format == "safetensors"

        if self._http_endpoint_reachable(self.env.local_llm_base_url):
            return True

        if backend in {"strata", "auto"} and self.env.strata_auto_start:
            return self.ensure_strata_running()

        return False

    def _resolve_route(self, tier: ModelTier, force_cloud: bool = False) -> tuple[str, str]:
        """Select (provider, model_name) according to Strata routing mode & availability."""
        mode = (self.config.llm.strata_routing_mode or "hybrid").lower()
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
                    "Local Strata server unavailable; routing %s tier to Gemini fallback.",
                    tier.value,
                )
                return ("gemini", self.env.gemini_fast_model)
            return ("openai_compatible", self.env.llm_model)

        if preferred == "gemini":
            if self._has_gemini_key():
                return ("gemini", self.env.gemini_model or tier_cfg.model)
            if self._is_local_ready():
                logger.info(
                    "GEMINI_API_KEY not set; routing %s tier to local Qwen4 Strata.",
                    tier.value,
                )
                return ("local_qwen4", self.env.local_llm_model)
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
            api_key=api_key or "not-needed",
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

    def _call_strata_hf(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> str:
        if self.weights_info.format != "safetensors":
            raise RuntimeError(
                f"No Safetensors checkpoints found in {self.weights_info.weights_dir}"
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers and torch are required for direct Safetensors loading."
            ) from exc

        if self._hf_pipeline is None:
            model_dir = str(self.weights_info.weights_dir)
            tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
                trust_remote_code=True,
            )
            self._hf_pipeline = (tokenizer, model)

        tokenizer, model = self._hf_pipeline
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
        do_sample = temperature > 0.0
        output_ids = model.generate(
            **inputs,
            max_new_tokens=2048,
            temperature=temperature if do_sample else None,
            do_sample=do_sample,
        )
        generated = output_ids[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()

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
            backend = self.env.local_llm_backend.lower()
            if backend == "strata_hf" and self.weights_info.format == "safetensors":
                return self._call_strata_hf(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                )
            if not self._http_endpoint_reachable(self.env.local_llm_base_url):
                self.ensure_strata_running()
            return self._call_openai_compatible(
                base_url=self.env.local_llm_base_url,
                api_key=self.env.local_llm_api_key,
                model=model,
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
        """Execute a text completion using Strata tier routing with fallback."""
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
                and self.config.llm.strata_routing_mode != "local_only"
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
                attempt == retries and self.config.llm.strata_routing_mode == "auto_escalate"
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
                    and self.config.llm.strata_routing_mode != "local_only"
                ):
                    force_cloud = True

        raise RuntimeError(
            f"Structured JSON generation failed after {retries} attempts. Last error: {last_error}"
        )
