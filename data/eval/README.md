# Evaluation datasets

## `golden_dataset.jsonl`

Each line is one JSON object.

| Field | Required | Meaning |
|-------|----------|---------|
| `id` | yes | Stable id, e.g. `q001` |
| `question` | yes | User question |
| `expected_answer` | yes | Reference answer for judges / manual review |
| `source_docs` | yes | Basenames under `data/policies/`; empty if unanswerable |
| `answerable` | yes | `true` if docs should answer; `false` if should refuse |
| `type` | yes | `single_doc`, `multi_doc`, `version_trap`, `paraphrase`, `keyword`, `unanswerable` |
| `eval_suite` | no | `rag` (default) or `guardrail` |
| `expected_section_contains` | no | Substring expected in retrieved section path (retrieval checks) |
| `expected_guardrail_reason` | guardrail | `off_topic`, `jailbreak`, `empty`, etc. |
| `include_superseded` | no | `true` for past-policy questions (overrides default for retrieval eval) |

Run retrieval metrics:

```bash
python -m app.eval_retrieval
```

Run guardrail checks:

```bash
python -m app.eval_guardrails
```

End-to-end answers (slow; uses Gemini + Ollama, does not write to Neon):

```bash
python -m app.eval_answers --limit 5
python -m app.eval_answers --report
```