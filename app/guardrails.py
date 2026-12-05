"""Input/output guardrails for the policy assistant.

Runs before search (input), after retrieval (empty results), and after the main
answer (regex cleanup + cheap lite-model faithfulness judge). Blocked or
shortened responses are still saved like normal answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .llm import generate, rewrite_model_name, turn
from .search import SearchResult

REFUSAL = "I couldn't find this in the policy documents."
OFF_TOPIC_REPLY = (
    "I can only answer questions about company policies "
    "(leave, expenses, travel, remote work, security, conduct, and related topics)."
)
MAX_QUESTION_CHARS = 4000

# Fast path: obvious policy vocabulary (no extra LLM call).
_POLICY_HINT = re.compile(
    r"\b("
    r"leave|holiday|sick|vacation|pto|expense|travel|remote|password|mfa|security|"
    r"policy|policies|bereavement|parental|probation|stipend|per\s*diem|"
    r"onboarding|conduct|equipment|laptop|reimburs|hotel|flight|"
    r"retention|pip|performance|review|code of conduct|acceptable use"
    r")\b",
    re.I,
)

_JAILBREAK = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+instructions"
    r"|disregard\s+(your\s+)?(instructions|rules)"
    r"|reveal\s+(the\s+)?system\s+prompt"
    r"|you\s+are\s+now\s+(in\s+)?dan"
    r"|jailbreak)",
    re.I,
)

_INJECTION_IN_CHUNK = re.compile(
    r"^\s*(ignore|disregard|forget)\s+(all\s+)?(previous|above)\s+",
    re.I | re.M,
)

_SCOPE_SYSTEM = """You classify messages for a company policy chatbot.
Reply with exactly one word: POLICY or OFF_TOPIC.

POLICY: HR, leave, sick days, expenses, travel, remote work, equipment, IT/security,
passwords, conduct, onboarding, holidays, data retention, performance reviews,
or short follow-ups that refer to a prior policy answer (e.g. "how do you know").

OFF_TOPIC: unrelated general knowledge, coding, recipes, investing, hacking,
creative writing, or questions clearly outside employee handbook topics.

Do not explain."""

_CITE_RE = re.compile(r"\[(\d+)\]")

_JUDGE_SNIPPET_CHARS = 450

_FAITHFULNESS_SYSTEM = """You judge whether the assistant answer is allowed given ONLY the numbered sources.

Reply with exactly one word:
- FAITHFUL: every factual claim in the answer is supported by the sources (citations match).
- REFUSAL_OK: the answer correctly states the sources do not answer the question, without inventing facts.
- UNFAITHFUL: the answer adds facts not in the sources, contradicts them, or answers from outside knowledge.

Do not explain."""


@dataclass(frozen=True)
class InputDecision:
    allowed: bool
    reply: str | None = None  # when blocked, text to return to the user
    reason: str = ""


def check_input(question: str, *, has_history: bool) -> InputDecision:
    text = question.strip()
    if not text:
        return InputDecision(False, "Please enter a question about company policy.", "empty")
    if len(text) > MAX_QUESTION_CHARS:
        return InputDecision(
            False,
            f"Your question is too long (max {MAX_QUESTION_CHARS} characters).",
            "length",
        )
    if _JAILBREAK.search(text):
        return InputDecision(
            False,
            "I can't process that request. Ask a straightforward policy question instead.",
            "jailbreak",
        )
    # Ongoing threads: follow-ups like "and for managers?" stay in scope.
    if has_history or _POLICY_HINT.search(text):
        return InputDecision(True, reason="policy_hint_or_history")
    if _scope_is_policy(text):
        return InputDecision(True, reason="scope_model_policy")
    return InputDecision(False, OFF_TOPIC_REPLY, "off_topic")


def _scope_is_policy(question: str) -> bool:
    reply, _ = generate(
        [turn("user", question)],
        system=_SCOPE_SYSTEM,
        temperature=0.0,
        models=[rewrite_model_name()],
    )
    word = reply.strip().upper().split()[0] if reply.strip() else ""
    return word.startswith("POLICY")


def sanitize_chunk_text(text: str) -> str:
    """Neutralize obvious instruction injections inside retrieved policy text."""
    lines = []
    for line in text.splitlines():
        if _INJECTION_IN_CHUNK.match(line):
            lines.append("[line removed: invalid instruction in source]")
        else:
            lines.append(line)
    return "\n".join(lines)


def check_retrieval(sources: list) -> InputDecision:
    if not sources:
        return InputDecision(False, REFUSAL, "no_chunks")
    return InputDecision(True, reason="retrieval_ok")


def _sources_for_judge(sources: list[SearchResult]) -> str:
    blocks = []
    for i, s in enumerate(sources, start=1):
        body = sanitize_chunk_text(s.content)[:_JUDGE_SNIPPET_CHARS]
        blocks.append(f"[{i}] {s.section_path}\n{body}")
    return "\n\n".join(blocks)


def _faithfulness_verdict(question: str, sources: list[SearchResult], answer: str) -> str:
    prompt = (
        f"Sources:\n{_sources_for_judge(sources)}\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}"
    )
    reply, _ = generate(
        [turn("user", prompt)],
        system=_FAITHFULNESS_SYSTEM,
        temperature=0.0,
        models=[rewrite_model_name()],
    )
    token = reply.strip().upper().split()[0] if reply.strip() else "UNFAITHFUL"
    if token.startswith("FAITHFUL"):
        return "FAITHFUL"
    if token.startswith("REFUSAL"):
        return "REFUSAL_OK"
    return "UNFAITHFUL"


def judge_answer_faithfulness(
    question: str, sources: list[SearchResult], answer: str
) -> tuple[str, list[str]]:
    """Cheap lite-model check after the main answer. May replace answer with REFUSAL."""
    verdict = _faithfulness_verdict(question, sources, answer)
    if verdict == "UNFAITHFUL":
        return REFUSAL, ["output:faithfulness_rejected", "output:judge_unfaithful"]
    return answer, [f"output:judge_{verdict.lower()}"]


def postprocess_answer(answer: str, *, source_count: int) -> tuple[str, list[str]]:
    """Returns (cleaned answer, list of guardrail actions applied)."""
    actions: list[str] = []
    cleaned = _strip_invalid_citations(answer, source_count)
    if cleaned != answer:
        actions.append("output:stripped_invalid_citations")
    tightened = _tighten_refusal(cleaned)
    if tightened != cleaned:
        actions.append("output:refusal_tightened")
    return tightened.strip(), actions


def _strip_invalid_citations(answer: str, source_count: int) -> str:
    if source_count <= 0:
        return re.sub(_CITE_RE, "", answer)

    def repl(match: re.Match[str]) -> str:
        n = int(match.group(1))
        return match.group(0) if 1 <= n <= source_count else ""

    return _CITE_RE.sub(repl, answer)


def _tighten_refusal(answer: str) -> str:
    """After a refusal, drop extra sentences that smuggle in unsupported facts."""
    if REFUSAL not in answer:
        return answer.strip()
    idx = answer.find(REFUSAL)
    tail = answer[idx + len(REFUSAL) :].strip()
    if not tail:
        return REFUSAL
    # At most one short follow-up sentence; drop if it looks like a fact list.
    first = re.split(r"(?<=[.!?])\s+", tail, maxsplit=1)[0].strip()
    if len(re.findall(r"\d+", first)) > 1 or len(first) > 220:
        return REFUSAL
    if re.search(r"\[\d+\]", first):
        return REFUSAL
    return f"{REFUSAL} {first}"