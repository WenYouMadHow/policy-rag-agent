"""Hybrid retrieval over policy chunks: vector + full-text, fused with
reciprocal rank fusion (RRF).

Only current documents are searched by default. Pass include_superseded=True
for questions about past versions of a policy.

Try it: python -m app.search "how many sick days do I get?"
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Literal

from .db import connect
from .embeddings import embed, vector_literal

RRF_K = 60  # standard RRF constant; dampens the gap between rank 1 and rank 2
CANDIDATES = 20  # results taken from each search before fusion

Mode = Literal["hybrid", "vector", "keyword"]


@dataclass
class SearchResult:
    chunk_id: int
    document_id: str
    source_path: str
    title: str
    status: str
    document_hash: str
    chunk_index: int
    section_path: str | None
    content: str
    score: float = 0.0
    vector_rank: int | None = None
    keyword_rank: int | None = None


# Column order must match the first fields of SearchResult.
_COLUMNS = """
    c.id, c.document_id::text, d.source_path, d.title, d.status, d.content_hash,
    c.chunk_index, c.section_path, c.content
"""

_VECTOR_SQL = f"""
    select {_COLUMNS}
    from chunks c
    join documents d on d.id = c.document_id
    where (%(include_superseded)s or d.status = 'current')
    order by c.embedding <=> %(qvec)s::vector
    limit %(limit)s
"""

# Terms are OR-ed: a question rarely contains every word of the chunk that answers it.
_KEYWORD_SQL = f"""
    select {_COLUMNS}
    from chunks c
    join documents d on d.id = c.document_id
    cross join lateral (
        select replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery as q
    ) tq
    where c.content_tsv @@ tq.q
      and (%(include_superseded)s or d.status = 'current')
    order by ts_rank_cd(c.content_tsv, tq.q) desc
    limit %(limit)s
"""


def search(
    query: str,
    k: int = 5,
    mode: Mode = "hybrid",
    include_superseded: bool = False,
) -> list[SearchResult]:
    params = {
        "query": query,
        "include_superseded": include_superseded,
        "limit": CANDIDATES if mode == "hybrid" else k,
    }
    if mode in ("hybrid", "vector"):
        params["qvec"] = vector_literal(embed([query])[0])

    results: dict[int, SearchResult] = {}
    with connect() as conn:
        if mode in ("hybrid", "vector"):
            # A filtered HNSW scan can return fewer than `limit` rows; iterative
            # scanning keeps searching until enough rows pass the filter.
            conn.execute("set local hnsw.iterative_scan = relaxed_order")
            for rank, row in enumerate(conn.execute(_VECTOR_SQL, params), start=1):
                result = results.setdefault(row[0], SearchResult(*row))
                result.vector_rank = rank
                result.score += 1 / (RRF_K + rank)
        if mode in ("hybrid", "keyword"):
            for rank, row in enumerate(conn.execute(_KEYWORD_SQL, params), start=1):
                result = results.setdefault(row[0], SearchResult(*row))
                result.keyword_rank = rank
                result.score += 1 / (RRF_K + rank)

    # RRF scores tie often (ranks 1+3 equal 2+2); break ties by vector rank.
    return sorted(
        results.values(),
        key=lambda r: (-r.score, r.vector_rank or CANDIDATES + 1),
    )[:k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search policy chunks.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    parser.add_argument("--include-superseded", action="store_true")
    args = parser.parse_args()

    for i, r in enumerate(search(args.query, args.k, args.mode, args.include_superseded), start=1):
        print(
            f"{i}. {r.score:.4f}  vector#{r.vector_rank or '-'} keyword#{r.keyword_rank or '-'}  "
            f"{r.source_path.split('/')[-1]} [{r.status}]  {r.section_path}"
        )


if __name__ == "__main__":
    main()
