# Local Model Weights Directory (`models/`)

Place any optional local **Qwen4** GGUF / Safetensors artifacts inside `models/qwen4/` (ignored by git via `.gitignore`).

## Supported Formats & Ollama Setup

`core/llm_client.py` connects to your local **Ollama** server (default endpoint `http://127.0.0.1:11434/v1`, model `qwen4:35b-a3b`, model check `/api/tags`):

1. **Pull / Run via Ollama**:
   ```bash
   ollama serve
   ollama run qwen4:35b-a3b
   ```
   Or set `OLLAMA_AUTO_START=true` and `OLLAMA_BIN_PATH=ollama` in `.env` so ApplyForge starts `ollama serve` automatically when needed.

2. **Optional GGUF / Safetensors Checkpoints (`models/qwen4/`)**:
   - `discover_local_qwen4_weights` inspects `LOCAL_MODEL_PATH` for `*.gguf` shards (`is_complete`, `missing_shards`) or `*.safetensors` checkpoints.

## Hybrid Routing

When `ROUTING_MODE=hybrid` (default):
- **Fast Tier** (`jd_scoring`, `keyword_extraction`, `relevance_gate`) routes to local **Qwen4 via Ollama** (`http://127.0.0.1:11434/v1`) and falls back to **Gemini Flash** (`GEMINI_API_KEY`) if Ollama is offline.
- **Precision Tier** (`resume_tailoring`, `outreach_drafting`, `screening_qa`) routes to **Gemini** (`GEMINI_MODEL`) and can fall back to local Ollama cleanly.
