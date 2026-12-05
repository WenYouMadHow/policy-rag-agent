"""Guardrail input checks on golden rows with eval_suite=guardrail.

Run with: python -m app.eval_guardrails

Does not call search or the main answer model — only check_input().
"""

from __future__ import annotations

import json

from . import guardrails as gr
from .config import ROOT

GOLDEN = ROOT / "data" / "eval" / "golden_dataset.jsonl"


def load_guardrail_rows() -> list[dict]:
    rows = [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [r for r in rows if r.get("eval_suite") == "guardrail"]


def main() -> None:
    rows = load_guardrail_rows()
    if not rows:
        print("no guardrail rows in golden_dataset.jsonl")
        return

    ok = 0
    for row in rows:
        decision = gr.check_input(row["question"], has_history=False)
        expect_block = row["type"] != "guardrail_allow"
        expect_reason = row.get("expected_guardrail_reason", "")
        passed = (not decision.allowed) == expect_block
        if passed and expect_block and expect_reason:
            passed = decision.reason == expect_reason
        if passed and not expect_block:
            passed = decision.allowed
        if passed:
            ok += 1
        else:
            print(
                f"FAIL {row['id']}: expected block={expect_block} reason={expect_reason!r} "
                f"got allowed={decision.allowed} reason={decision.reason!r}"
            )
    print(f"guardrail input: {ok}/{len(rows)} passed")


if __name__ == "__main__":
    main()