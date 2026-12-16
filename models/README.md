# Local Model Weights Directory (`models/`)

Place your local **Qwen4 (Strata architecture)** artifacts inside `models/qwen4/` (ignored by git via `.gitignore`).

## Supported Formats & Strata Engine Setup

`core/llm_client.py` connects to the **Strata** local inference engine (`https://github.com/niko1221/Strata`, default endpoint `http://127.0.0.1:8080/v1`, health check `/health`) and inspects `LOCAL_MODEL_PATH` (`./models/qwen4`) for:

1. **Strata Packs & Profiles (`*.strata`, `pack-trunk/`, `strata-*.json`)**:
   - Converted trunk packs produced by Strata's `qwen4_split_gguf.py` and `iq_pack.py`.
2. **Separated PLE Engram Table (`*ple*.gguf`)**:
   - Passed to Strata via `--ple-gguf` (`STRATA_PLE_GGUF_PATH`) so the large per-layer token embedding table stays in system RAM/SSD while active experts execute on GPU.
3. **Single or Split GGUF Checkpoints (`*.gguf` / `*-00001-of-0000N.gguf`)**:
   - `discover_local_qwen4_weights` verifies all shards in split GGUF sets (`is_complete`, `missing_shards`) before serving via Strata.

### Running Qwen4 with Strata
Start Strata on port `8080`:
```bash
strata serve --profile models/qwen4/strata-qwen4.json --port 8080
```
Or set `STRATA_AUTO_START=true` and `STRATA_BIN_PATH` in `.env` so ApplyForge launches `strata serve` automatically when needed.

## Hybrid Strata Routing

When `STRATA_ROUTING_MODE=hybrid` (default):
- **Fast Tier** (`jd_scoring`, `keyword_extraction`, `relevance_gate`) routes to local **Qwen4 via Strata** (`http://127.0.0.1:8080/v1`) and falls back to **Gemini Flash** (`GEMINI_API_KEY`) if the Strata server is offline or shards are incomplete.
- **Precision Tier** (`resume_tailoring`, `outreach_drafting`, `screening_qa`) routes to **Gemini** (`GEMINI_MODEL`) and can escalate/fall back cleanly.
