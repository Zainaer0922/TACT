# TACT: Turn-level Adaptive Coordination for Target-oriented Phone Call Assistants

An LLM-based assistant that answers phone calls on a user's behalf: it reads each caller turn, optionally conveys a preset message at the right moment, and replies naturally and safely.

**Pipeline:** scene recognition → reply-mode prediction → retrieval gating → RAG retrieval → response generation. RAG is optional — the assistant runs fine without any knowledge base.

## Files
- `offline.py` — core method + batch generation over a dataset.
- `interactive.py` — Gradio web demo (imports from `offline.py`).
- `RAG_kb/` — optional example knowledge base (metadata + vectors).

## Setup
```bash
pip install requests numpy tqdm gradio
```
Configure OpenAI-compatible endpoints via environment variables:
- `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` — chat (required)
- `EMBED_URL` / `EMBED_API_KEY` / `EMBED_MODEL` — embeddings (only for RAG)
- `SCENE_API_URL` — optional external scene service

## Usage
```bash
# interactive web demo (binds to localhost)
python interactive.py --port 7860

# batch generation (with knowledge base)
python offline.py --input in.jsonl --output out.jsonl \
  --kb_meta RAG_kb/meta_context_clustered.jsonl --kb_vec RAG_kb/vectors.npy

# run without a knowledge base — skips retrieval, only the chat model is used
python offline.py --input in.jsonl --output out.jsonl --disable_rag
DISABLE_RAG=1 python interactive.py --port 7860
```
