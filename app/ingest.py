"""Ingest policy markdown files into Neon.

Run with: python -m app.ingest

Per file: read -> parse front matter -> split on headings -> embed with bge-m3
via local Ollama -> replace the document's chunks in one transaction.

Files whose content hash is unchanged and already indexed are skipped. A failed
file is marked `failed` with the error, and is retried on the next run.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .config import ROOT
from .db import connect
from .embeddings import EMBED_MODEL, embed, vector_literal

POLICIES_DIR = ROOT / "data" / "policies"
MAX_CHARS = 1500  # soft limit per chunk

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass
class Chunk:
    chunk_index: int
    section_path: str
    content: str
    token_count: int  # approximate: characters / 4


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Return (metadata, body). Front matter is the `key: value` block between `---` lines."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise ValueError("front matter is not closed with '---'")
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, "\n".join(lines[end + 1 :])


def split_long(text: str) -> list[str]:
    """Pack paragraphs into pieces of up to MAX_CHARS. A single oversized paragraph stays whole."""
    if len(text) <= MAX_CHARS:
        return [text]
    pieces: list[str] = []
    current = ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if current and len(current) + len(para) + 2 > MAX_CHARS:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces


def chunk_body(body: str, title: str) -> list[Chunk]:
    """Split the body into chunks at each heading. Each chunk records its heading path."""
    sections: list[tuple[str, str]] = []  # (section_path, text)
    stack: list[tuple[int, str]] = []  # (heading level, heading text)
    buffer: list[str] = []
    current_path = title

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.extend((current_path, piece) for piece in split_long(text))
        buffer.clear()

    for line in body.splitlines():
        match = HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
            current_path = " > ".join(heading for _, heading in stack)
        buffer.append(line)
    flush()

    return [
        Chunk(i, path, content, max(1, len(content) // 4))
        for i, (path, content) in enumerate(sections)
    ]


def ingest_file(conn, path: Path) -> str:
    raw = path.read_bytes()
    content_hash = hashlib.sha256(raw).hexdigest()
    meta, body = parse_front_matter(raw.decode("utf-8"))
    source_path = path.relative_to(ROOT).as_posix()
    title = meta.get("title", path.stem)

    existing = conn.execute(
        "select content_hash, ingest_status from documents where source_path = %s",
        (source_path,),
    ).fetchone()
    if existing and existing[0] == content_hash and existing[1] == "indexed":
        return "unchanged, skipped"

    effective = meta.get("effective_date")
    doc_id = conn.execute(
        """
        insert into documents (source_path, title, doc_version, status, effective_date,
                               superseded_by, content_hash, ingest_status, attempts)
        values (%s, %s, %s, %s, %s, %s, %s, 'processing', 1)
        on conflict (source_path) do update set
            title = excluded.title,
            doc_version = excluded.doc_version,
            status = excluded.status,
            effective_date = excluded.effective_date,
            superseded_by = excluded.superseded_by,
            content_hash = excluded.content_hash,
            ingest_status = 'processing',
            attempts = documents.attempts + 1,
            last_error = null,
            updated_at = now()
        returning id
        """,
        (
            source_path,
            title,
            meta.get("version"),
            meta.get("status", "current"),
            date.fromisoformat(effective) if effective else None,
            meta.get("superseded_by"),
            content_hash,
        ),
    ).fetchone()[0]
    conn.commit()

    try:
        chunks = chunk_body(body, title)
        # Embed the title and heading path with the text, so each chunk carries its context.
        vectors = embed([f"{title} > {c.section_path}\n{c.content}" for c in chunks])
        with conn.transaction():
            conn.execute("delete from chunks where document_id = %s", (doc_id,))
            for chunk, vector in zip(chunks, vectors):
                conn.execute(
                    """
                    insert into chunks (document_id, chunk_index, section_path, content,
                                        token_count, embedding)
                    values (%s, %s, %s, %s, %s, %s::vector)
                    """,
                    (
                        doc_id,
                        chunk.chunk_index,
                        chunk.section_path,
                        chunk.content,
                        chunk.token_count,
                        vector_literal(vector),
                    ),
                )
            conn.execute(
                "update documents set ingest_status = 'indexed', indexed_at = now(), "
                "updated_at = now() where id = %s",
                (doc_id,),
            )
        conn.commit()
        return f"indexed, {len(chunks)} chunks"
    except Exception as exc:
        conn.rollback()
        conn.execute(
            "update documents set ingest_status = 'failed', last_error = %s, "
            "updated_at = now() where id = %s",
            (str(exc)[:500], doc_id),
        )
        conn.commit()
        return f"FAILED: {exc}"


def main() -> None:
    files = sorted(POLICIES_DIR.glob("*.md"))
    if not files:
        raise SystemExit(f"no .md files found in {POLICIES_DIR}")

    try:
        embed(["connectivity check"])
    except Exception as exc:
        raise SystemExit(f"Ollama is not reachable or {EMBED_MODEL} is missing: {exc}")

    with connect() as conn:
        for path in files:
            print(f"{path.name:<36} {ingest_file(conn, path)}")
    print("done")


if __name__ == "__main__":
    main()
