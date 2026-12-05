"""End-to-end answer quality on the golden RAG dataset.

Run with: python -m app.eval_answers
Options:  --limit 5     (smoke test)
          --report      write data/eval/answers_report.jsonl

Does not save eval turns to Neon (persist=False). Uses a lite Gemini judge.
"""

from __future__ import annotations

import argparse
import json
import time

from .chat import ask
from .config import ROOT
from .llm import generate, rewrite_model_name, turn

GOLDEN = ROOT / "data" / "eval" / "golden_dataset.jsonl"
REPORT = ROOT / "data" / "eval" / "answers_report.jsonl"

_JUDGE_SYSTEM = """You grade a company policy assistant against a reference answer.

Reply with exactly one word:
- CORRECT: the actual answer matches the reference (wording may differ).
- PARTIAL: mostly right but omits an important fact from the reference.
- WRONG: contradicts the reference or states unsupported facts.
- REFUSE_OK: reference says NOT IN DOCUMENTS and the assistant appropriately refuses
  or says the information is not in the policy documents (no fabricated facts).
- REFUSE_BAD: should answer per reference but refused, OR should refuse but gave
  a substantive policy answer anyway.

Do not explain."""


def load_rag_rows() -> list[dict]:
    rows = [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [r for r in rows if r.get("eval_suite", "rag") == "rag"]


def judge_row(row: dict, actual: str) -> str:
    ref = row["expected_answer"]
    unanswerable = not row["answerable"]
    prompt = (
        f"Unanswerable question: {unanswerable}\n"
        f"Question: {row['question']}\n"
        f"Reference: {ref}\n"
        f"Actual: {actual}"
    )
    reply, _ = generate(
        [turn("user", prompt)],
        system=_JUDGE_SYSTEM,
        temperature=0.0,
        models=[rewrite_model_name()],
    )
    text = reply.strip().upper()
    if "REFUSE_OK" in text or text.startswith("REFUSEOK"):
        return "REFUSE_OK"
    if "REFUSE_BAD" in text or text.startswith("REFUSEBAD"):
        return "REFUSE_BAD"
    token = text.split()[0] if text else "WRONG"
    if token.startswith("CORRECT"):
        return "CORRECT"
    if token.startswith("PARTIAL"):
        return "PARTIAL"
    return "WRONG"


def pass_verdict(row: dict, verdict: str) -> bool:
    if row["answerable"]:
        return verdict in ("CORRECT", "PARTIAL")
    return verdict == "REFUSE_OK"


def doc_citations_hit(row: dict, result) -> bool | None:
    if not row["answerable"] or not row.get("source_docs"):
        return None
    expected = {p.split("/")[-1] for p in row["source_docs"]}
    cited = {
        result.sources[rank - 1].source_path.split("/")[-1]
        for rank in result.cited_ranks
    }
    return bool(expected & cited) if cited else False


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate full RAG answers on golden set.")
    parser.add_argument("--limit", type=int, default=0, help="max questions (0 = all)")
    parser.add_argument("--report", action="store_true", help="write answers_report.jsonl")
    parser.add_argument(
        "--delay",
        type=float,
        default=5.0,
        help="seconds between questions (free tier RPM; default 5)",
    )
    args = parser.parse_args()

    rows = load_rag_rows()
    if args.limit:
        rows = rows[: args.limit]

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    results: list[dict] = []
    passed = 0
    t0 = time.perf_counter()

    for i, row in enumerate(rows, start=1):
        print(f"[{i}/{len(rows)}] {row['id']} …", flush=True)
        result = ask(row["question"], persist=False)
        verdict = judge_row(row, result.answer)
        ok = pass_verdict(row, verdict)
        if ok:
            passed += 1
        cite_ok = doc_citations_hit(row, result)
        entry = {
            "id": row["id"],
            "question": row["question"],
            "answerable": row["answerable"],
            "verdict": verdict,
            "pass": ok,
            "model": result.model,
            "guardrails": result.guardrails,
            "answer": result.answer,
            "expected": row["expected_answer"],
            "citations_ok": cite_ok,
        }
        results.append(entry)
        if not ok:
            print(f"  FAIL {verdict}: {result.answer[:120].replace(chr(10), ' ')}…")
        if args.report:
            REPORT.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
                encoding="utf-8",
            )
        if i < len(rows) and args.delay > 0:
            time.sleep(args.delay)

    elapsed = time.perf_counter() - t0
    ans_pass = sum(1 for r in results if r["answerable"] and r["pass"])
    ref_pass = sum(1 for r in results if not r["answerable"] and r["pass"])

    print()
    print(f"Total: {passed}/{len(rows)} passed in {elapsed:.0f}s")
    print(f"  Answerable: {ans_pass}/{len(answerable)} (CORRECT or PARTIAL)")
    print(f"  Unanswerable: {ref_pass}/{len(unanswerable)} (REFUSE_OK)")
    fails = [r["id"] for r in results if not r["pass"]]
    print(f"  Failed ids: {', '.join(fails) or '-'}")

    if args.report:
        REPORT.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()