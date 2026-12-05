-- 0001_init: documents, chunks (pgvector + full-text), chat history.
-- Embedding dimension matches bge-m3 (1024). Changing it means a new migration
-- and re-embedding every chunk.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per policy file. status drives retrieval: only 'current' documents
-- are searched by default, so superseded versions do not answer questions.
CREATE TABLE documents (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source_path     text NOT NULL UNIQUE,         -- e.g. data/policies/leave_policy_2026.md
    title           text NOT NULL,
    doc_version     text,
    status          text NOT NULL DEFAULT 'current'
                    CHECK (status IN ('current', 'superseded', 'draft')),
    effective_date  date,
    superseded_by   text,                         -- source_path of the replacing document
    content_hash    text NOT NULL,                -- sha256 of the file; unchanged files are skipped
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id     uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index     integer NOT NULL,
    section_path    text,                         -- e.g. "Leave Policy (2026) > 1. Annual leave"
    content         text NOT NULL,
    token_count     integer NOT NULL,
    embedding       vector(1024) NOT NULL,
    content_tsv     tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_content_tsv_gin ON chunks USING gin (content_tsv);
CREATE INDEX chunks_document_id_idx ON chunks (document_id);

-- Chat history.
CREATE TABLE conversations (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    title           text,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE messages (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id     uuid NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    role                text NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'system')),
    content             text NOT NULL,
    retrieved_chunk_ids bigint[] NOT NULL DEFAULT '{}',  -- chunks used for this answer (no FK on arrays)
    model               text,
    trace_id            text,                             -- Langfuse trace, when tracing is on
    created_at          timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX messages_conversation_created_idx ON messages (conversation_id, created_at);
