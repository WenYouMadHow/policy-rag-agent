"""Retrieval quality on the golden dataset. Run with: python -m app.eval_retrieval

For each answerable RAG row (eval_suite=rag), checks whether all expected source
documents appear in the top K results and computes MRR. Optional
expected_section_contains checks the top-1 section path.

Version / past-policy rows set include_superseded=true on the row.
"""

from __future__ import annotations

import json

from .config import ROOT
from .search import Mode, search

GOLDEN = ROOT / "data" / "eval" / "golden_dataset.jsonl"
K = 5


def load_rag_rows() -> list[dict]:
    rows = [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [
        r
        for r in rows
        if r.get("eval_suite", "rag") == "rag" and r.get("answerable")
    ]


def file_name(path: str) -> str:
    return path.split("/")[-1]


def doc_basenames(paths: list[str]) -> set[str]:
    return {file_name(p) for p in paths}


def include_superseded(row: dict) -> bool:
    if "include_superseded" in row:
        return bool(row["include_superseded"])
    return row.get("type") == "version_trap"


def evaluate(mode: Mode, rows: list[dict]) -> tuple[int, int, float, list[str]]:
    doc_hits, section_hits, reciprocal_ranks, misses = 0, 0, 0.0, []
    section_total = sum(1 for r in rows if r.get("expected_section_contains"))

    for row in rows:
        results = search(
            row["question"],
            k=K,
            mode=mode,
            include_superseded=include_superseded(row),
        )
        found = [file_name(r.source_path) for r in results]
        expected = doc_basenames(row["source_docs"])
        doc_ok = expected <= set(found)
        if doc_ok:
            doc_hits += 1
        else:
            misses.append(row["id"])

        if row.get("expected_section_contains") and results:
            needle = row["expected_section_contains"]
            if results[0].section_path and needle in results[0].section_path:
                section_hits += 1

        first = next((i for i, f in enumerate(found, start=1) if f in expected), None)
        reciprocal_ranks += 1 / first if first else 0.0

    return doc_hits, section_hits, reciprocal_ranks / len(rows), misses


def main() -> None:
    rows = load_rag_rows()
    section_total = sum(1 for r in rows if r.get("expected_section_contains"))

    print(f"{len(rows)} answerable RAG questions, top {K}")
    print(f"{'mode':<8} {'docs@k':>10} {'MRR':>7}  {'section@1':>12}  misses")
    for mode in ("vector", "keyword", "hybrid"):
        doc_hits, section_hits, mrr, misses = evaluate(mode, rows)
        section_col = (
            f"{section_hits}/{section_total}" if section_total else "n/a"
        )
        print(
            f"{mode:<8} {f'{doc_hits}/{len(rows)}':>10} {mrr:>7.3f}  "
            f"{section_col:>12}  {', '.join(misses) or '-'}"
        )


if __name__ == "__main__":
    main()