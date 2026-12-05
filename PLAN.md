# Policy RAG Agent - Project Plan

Source of truth for decisions. Update this file when a decision changes.

## Goal

An agentic RAG system over policy documents, built on free tiers and open-source
tools. Scope: RAG, agent (router + corrective loop), embeddings, queues,
evaluations, chat history, observability.

## Constraints

- Free or open-source wherever possible. AWS free tier is available and OK for deployment.
- Dev machine: Windows, Ryzen 5 7600X, 16 GB RAM, RTX 4060 (8 GB VRAM).
- Python 3.13, venv at `.venv`. Ollama, Docker, and Git are installed.
- Never print or log connection strings or API keys.

## Decided stack

| Part | Choice |
|---|---|
| General LLM calls (answers, router, judge) | Gemini API (free tier): `gemini-3.5-flash-lite` by default (fast, no thinking mode). Fallback `gemini-3.1-flash-lite` on 5xx/429. Override with `GEMINI_MODEL`, `GEMINI_REWRITE_MODEL`, `GEMINI_FALLBACK_MODEL`. |
| Vector + keyword store | Neon free tier Postgres (pgvector + full-text search) |
| Observability | Langfuse free tier |
| Queues | Amazon SQS: ingestion queue and eval queue, each with a DLQ |
| File uploads | Amazon S3 |
| Compute | AWS Lambda (ingestion worker, API/agent, eval judge). EC2 only if a job needs it. |
| Job status | DynamoDB |
| Eval trace storage | Amazon RDS Postgres (traces exported from the chat app via SQS) |
| CI | GitHub Actions: golden dataset gate |
| Tool server | Own `rag-tools` MCP server (Streamable HTTP): `search_docs`, `get_chunk`, `ingest_status`, `create_ticket` |

## Recommended, not yet confirmed

- **Embeddings:** `bge-m3` (1024 dimensions) served by local Ollama (`ollama pull bge-m3`, endpoint `/api/embed`). Ollama uses the RTX 4060. No PyTorch install needed for embeddings. Vectors are normalized, so cosine and dot product give the same ranking.
  - Reranking, if added later: `bge-reranker-v2-m3` needs PyTorch. Defer until retrieval quality is measured.
  - Ingestion runs locally (decided). Queries use the same local model.
- **Chat history:** conversations and messages tables in Neon, next to the chunks. Citations go in `message_citations`, keyed by `(document_id, chunk_index)` with a snapshot of the chunk text and the document hash, because re-ingestion changes chunk ids.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Async ingestion"]
        U1[Upload docs] --> S3[(S3)]
        S3 --> Q1[[SQS ingestion-queue]]
        Q1 --> W1[Ingestion worker Lambda]
        Q1 -.->|3 failed retries| DLQ1[[ingestion-dlq]]
        W1 -->|chunk + embed + dedupe| NEON[(Neon: pgvector + FTS + chat history)]
        W1 -->|job status| DDB[(DynamoDB)]
    end
    subgraph Runtime["2. Agentic RAG runtime"]
        U2[User query] --> API[API / agent Lambda]
        API <-->|hybrid search + rerank| NEON
        API <-->|tools / state| DDB
        API -->|streamed cited answer| U2
        API -->|traces| LF[Langfuse]
    end
    subgraph Eval["3. Evaluation"]
        API -->|trace event| Q2[[SQS eval-queue]]
        Q2 --> W2[Eval judge Lambda: Gemini as judge]
        Q2 -.->|failed parse / rate limit| DLQ2[[eval-dlq]]
        W2 -->|faithfulness + relevance| RDS[(RDS Postgres: traces + scores)]
        CI[GitHub Actions] -->|golden dataset gate| API
    end
    subgraph MCP["4. MCP"]
        API --> M[rag-tools MCP server]
    end
```

## Risks to resolve before deploying

1. **Lambda and RDS networking.** A Lambda inside a VPC cannot reach the internet (Gemini, Neon, Langfuse) without a NAT gateway, which is not free. Options: make RDS publicly reachable with a locked-down security group and keep Lambda outside the VPC, or store traces in Neon instead of RDS.
2. **Query-time embeddings on Lambda.** Queries must be embedded with the same model as the chunks. bge-m3 is about 2 GB, so it needs a container-image Lambda on CPU, with slow cold starts. The GPU is only available on the dev machine.
3. **Gemini free-tier rate limits.** The judge worker will hit them. The eval queue and its DLQ must retry with backoff.
4. **AWS free-tier limits.** Check what the account's plan covers for RDS and EC2, and when it expires.
5. **MCP sessions on Lambda.** Use stateless Streamable HTTP, or keep session state in DynamoDB.

## Build order

1. Local first: schema in Neon, ingestion script, embeddings on the GPU, hybrid search and rerank. Measure retrieval quality on a golden dataset.
2. Guardrails: `app/guardrails.py` on input (scope/jailbreak), retrieval (empty), output (citations/refusal). Wired in `ask()`.
3. Agent: Gemini answers with citations, router, corrective loop, chat history, Langfuse tracing.
4. MCP server wrapping the tools.
5. Eval pipeline: trace events, SQS, judge worker, RDS, CI gate.
6. AWS deployment: S3, SQS, Lambda, DynamoDB, auth.

## Langfuse (local)

Set in `.env.local` (never commit):

- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` — from [Langfuse Cloud](https://cloud.langfuse.com) project settings
- Optional `LANGFUSE_BASE_URL` (default EU cloud host if omitted)

When keys are set, each `ask()` creates a trace (`policy-ask`) with guardrail, retriever, and generation spans. Langfuse `session_id` is the Neon `conversations.id`. Per turn, `assistant_message_id` / `user_message_id` are pre-allocated before the trace starts and stored in trace metadata (same ids as `messages.id`). The Langfuse trace id is stored on the assistant row in `messages.trace_id` and returned from `POST /api/chat` as `trace_id`. `GET /api/health` reports `langfuse: true|false`.

## Needed from you

- Policy documents in `data/policies/` (10 to 15, mixed Markdown and PDF, with versioned and overlapping policies and unanswerable questions).
- 20 to 30 questions with expected answers and source documents (golden dataset).
- Decisions still open: auth method for the API, what `create_ticket` writes to, API Gateway vs Lambda Function URL for streaming.
