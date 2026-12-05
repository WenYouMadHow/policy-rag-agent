"""Langfuse tracing (optional). Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in
.env.local — https://cloud.langfuse.com

One Langfuse **trace** per user message. Steps (guardrails, retrieval, LLM) are **child**
spans under a single root span via span.start_as_current_observation().

No-op when keys are missing.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

from .search import SearchResult

try:
    from langfuse import get_client, propagate_attributes
except ImportError:  # pragma: no cover
    get_client = None  # type: ignore[assignment,misc]
    propagate_attributes = None  # type: ignore[assignment,misc]

TRACE_NAME = "policy-ask"
ROOT_SPAN_NAME = "chat-turn"


def enabled() -> bool:
    return bool(
        get_client is not None
        and os.environ.get("LANGFUSE_PUBLIC_KEY")
        and os.environ.get("LANGFUSE_SECRET_KEY")
    )


def _chunks_payload(sources: list[SearchResult]) -> list[dict[str, Any]]:
    return [
        {
            "rank": i,
            "document": s.source_path.split("/")[-1],
            "section": s.section_path,
            "status": s.status,
            "score": round(s.score, 4),
        }
        for i, s in enumerate(sources, start=1)
    ]


class TraceHandle:
    trace_id: str | None = None

    def guardrail(self, name: str, data: dict[str, Any]) -> None:
        return

    def retriever(self, query: str, sources: list[SearchResult]) -> None:
        return

    def generation(self, name: str, model: str, input_data: Any, output: str) -> None:
        return

    def complete(
        self,
        *,
        answer: str,
        model: str,
        search_query: str,
        guardrails: list[str],
        refused: bool,
        conversation_id: str | None = None,
        assistant_message_id: str | None = None,
        user_message_id: str | None = None,
    ) -> None:
        return


class _LiveHandle(TraceHandle):
    def __init__(self, root: Any, trace_id: str | None) -> None:
        self._root = root
        self.trace_id = trace_id

    def guardrail(self, name: str, data: dict[str, Any]) -> None:
        with self._root.start_as_current_observation(
            as_type="guardrail", name=name, input=data, output=data
        ):
            pass

    def retriever(self, query: str, sources: list[SearchResult]) -> None:
        with self._root.start_as_current_observation(
            as_type="retriever",
            name="hybrid_search",
            input={"query": query},
            output=_chunks_payload(sources),
        ):
            pass

    def generation(self, name: str, model: str, input_data: Any, output: str) -> None:
        with self._root.start_as_current_observation(
            as_type="generation",
            name=name,
            model=model,
            input=input_data,
            output=output,
        ):
            pass

    def complete(
        self,
        *,
        answer: str,
        model: str,
        search_query: str,
        guardrails: list[str],
        refused: bool,
        conversation_id: str | None = None,
        assistant_message_id: str | None = None,
        user_message_id: str | None = None,
    ) -> None:
        meta: dict[str, Any] = {
            "search_query": search_query,
            "guardrails": guardrails,
            "refused": refused,
        }
        if conversation_id:
            meta["conversation_id"] = conversation_id
        if assistant_message_id:
            meta["message_id"] = assistant_message_id
            meta["assistant_message_id"] = assistant_message_id
        if user_message_id:
            meta["user_message_id"] = user_message_id
        self._root.update(
            output={"answer": answer, "model": model},
            metadata=meta,
        )


@contextmanager
def trace_ask(
    question: str,
    *,
    conversation_id: str | None = None,
    assistant_message_id: str | None = None,
    user_message_id: str | None = None,
) -> Iterator[TraceHandle]:
    if not enabled():
        yield TraceHandle()
        return

    lf = get_client()
    props: dict[str, Any] = {"trace_name": TRACE_NAME}
    if conversation_id:
        props["session_id"] = conversation_id

    with propagate_attributes(**props):
        with lf.start_as_current_observation(
            as_type="span",
            name=ROOT_SPAN_NAME,
            input={
                "question": question,
                "conversation_id": conversation_id,
                "assistant_message_id": assistant_message_id,
                "user_message_id": user_message_id,
            },
        ) as root:
            root_meta: dict[str, Any] = {}
            if conversation_id:
                root_meta["conversation_id"] = conversation_id
            if assistant_message_id:
                root_meta["assistant_message_id"] = assistant_message_id
                root_meta["message_id"] = assistant_message_id
            if user_message_id:
                root_meta["user_message_id"] = user_message_id
            if root_meta:
                root.update(metadata=root_meta)
            handle = _LiveHandle(root, lf.get_current_trace_id())
            try:
                yield handle
            finally:
                pass
    lf.flush()