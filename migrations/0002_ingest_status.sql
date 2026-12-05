-- 0002_ingest_status: pipeline state for each document.
-- `status` (current / superseded / draft) is the policy lifecycle.
-- `ingest_status` is where the document is in the indexing pipeline.

ALTER TABLE documents
    ADD COLUMN ingest_status text NOT NULL DEFAULT 'pending'
        CHECK (ingest_status IN ('pending', 'processing', 'indexed', 'failed')),
    ADD COLUMN attempts      integer NOT NULL DEFAULT 0,
    ADD COLUMN last_error    text,
    ADD COLUMN indexed_at    timestamptz;
