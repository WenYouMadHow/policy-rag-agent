"""Application settings.

Connection strings come from the process environment first (Lambda / CI), and
fall back to `.env.local`, which `neon deploy` / `neon env pull` writes locally.
Values are never logged or printed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# override=False: real environment variables win over the local file.
load_dotenv(ROOT / ".env.local", override=False)


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"{name} is not set. Run `neon deploy` (or `neon env pull`) in the "
            "project root, or set it in the environment."
        )
    return value


@dataclass(frozen=True)
class Settings:
    # Pooled (-pooler host, PgBouncer): normal application traffic.
    database_url: str = field(repr=False)
    # Direct: migrations, schema changes, CREATE EXTENSION, pg_dump.
    database_url_unpooled: str = field(repr=False)


def gemini_api_key() -> str:
    value = os.environ.get("GEMINI_API_KEY")
    if not value:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env.local or the environment.")
    return value


def get_settings() -> Settings:
    return Settings(
        database_url=_require("DATABASE_URL"),
        # Only needed for migrations; fall back to the pooled URL if absent.
        database_url_unpooled=os.environ.get("DATABASE_URL_UNPOOLED")
        or _require("DATABASE_URL"),
    )
