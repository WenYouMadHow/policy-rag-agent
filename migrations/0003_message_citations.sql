-- 0003_message_citations: citations that survive re-ingestion.
-- Re-ingestion replaces a document's chunks, so chunk ids change. Citations
-- point at (document_id, chunk_index) instead, and keep a snapshot of the text
-- the model saw. document_hash records the document version at answer time;
-- if it differs from documents.content_hash, the document has changed since.

CREATE TABLE message_citations (
    message_id      uuid NOT NULL REFERENCES messages (id) ON DELETE CASCADE,
    rank            integer NOT NULL,             -- 1 = top retrieved chunk
    document_id     uuid NOT NULL REFERENCES documents (id),  -- cited documents cannot be deleted
    chunk_index     integer NOT NULL,
    document_hash   text NOT NULL,
    section_path    text,
    content         text NOT NULL,                -- exact chunk text given to the model
    score           double precision,             -- retrieval score
    PRIMARY KEY (message_id, rank)
);

CREATE INDEX message_citations_chunk_idx ON message_citations (document_id, chunk_index);

ALTER TABLE messages DROP COLUMN retrieved_chunk_ids;

-- Covered by the unique (document_id, chunk_index) index.
DROP INDEX chunks_document_id_idx;
