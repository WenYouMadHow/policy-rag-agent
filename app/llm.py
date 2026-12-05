"""Gemini client (lite models by default: fast, cheap, no extended thinking).

GEMINI_MODEL answers questions. GEMINI_REWRITE_MODEL rewrites follow-ups for
search (defaults to the same lite model). GEMINI_FALLBACK_MODEL is tried once
on 5xx/429. API key: GEMINI_API_KEY.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from functools import lru_cache

from google import genai
from google.genai import errors, types

from .config import gemini_api_key

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_REWRITE_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"


def model_name() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def rewrite_model_name() -> str:
    return os.environ.get("GEMINI_REWRITE_MODEL", DEFAULT_REWRITE_MODEL)


def fallback_model_name() -> str:
    return os.environ.get("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    return genai.Client(api_key=gemini_api_key())


def _is_retryable(exc: errors.APIError) -> bool:
    return isinstance(exc, errors.ServerError) or exc.code == 429


def generate(
    contents: list[types.Content],
    system: str,
    temperature: float = 0.2,
    *,
    models: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Return (text, model that produced it)."""
    chain = list(models) if models else [model_name(), fallback_model_name()]
    # Drop duplicates while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for m in chain:
        if m not in seen:
            seen.add(m)
            unique.append(m)

    config = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
    for i, model in enumerate(unique):
        response = None
        for attempt in range(5):
            try:
                response = _client().models.generate_content(
                    model=model, contents=contents, config=config
                )
                break
            except errors.APIError as exc:
                if exc.code == 429 and attempt + 1 < 5:
                    time.sleep(20)
                    continue
                if i + 1 < len(unique) and _is_retryable(exc):
                    response = None
                    break
                raise
        if response is None:
            continue
        if not response.text:
            raise RuntimeError("Gemini returned an empty response (possibly blocked by safety filters)")
        return response.text.strip(), model
    raise AssertionError("unreachable")


def turn(role: str, text: str) -> types.Content:
    """A conversation turn. Gemini uses 'model' for the assistant role."""
    return types.Content(role="model" if role == "assistant" else "user", parts=[types.Part(text=text)])