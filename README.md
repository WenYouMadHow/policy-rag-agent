# Policy RAG Agent

Agentic RAG over fictional company policy documents (**Northwind Analytics**): hybrid retrieval in Postgres, Gemini answers with citations, guardrails, golden-set evaluation, and Langfuse tracing.

> **Secrets:** Copy `.env.example` → `.env.local`. That file is gitignored and must not be committed.

## Stack

| Layer | Choice |
|-------|--------|
| Vector + FTS | Neon Postgres (pgvector + full-text) |
| Embeddings | [bge-m3](https://ollama.com/library/bge-m3) via local Ollama |
| LLM | Gemini API (`gemini-3.5-flash-lite`) |
| Observability | Langfuse (optional) |
| API / UI | FastAPI + static chat UI |

See [PLAN.md](PLAN.md) for architecture and build order.

## Prerequisites

- Python 3.13+, [Ollama](https://ollama.com/) with `ollama pull bge-m3`
- Neon database (or run `neon env pull` into `.env.local`)
- `GEMINI_API_KEY` from Google AI Studio

## Setup

```powershell
cd policy-rag-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env.local
# Edit .env.local with your keys (never commit this file)
python -m app.migrate
python -m app.ingest
```

## Run

```powershell
python -m app.server
```

- UI: http://127.0.0.1:8000/
- Health: http://127.0.0.1:8000/api/health

## Evaluation

```powershell
python -m app.eval_retrieval
python -m app.eval_guardrails
python -m app.eval_answers --limit 5
```

Dataset: [data/eval/golden_dataset.jsonl](data/eval/golden_dataset.jsonl) — see [data/eval/README.md](data/eval/README.md).

## License

MIT (add a LICENSE file if you publish publicly).