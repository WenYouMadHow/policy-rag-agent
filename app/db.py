"""Postgres connections for Neon.

- `connect()`          pooled URL, for app queries (API, agent, workers).
- `connect_direct()`   unpooled URL, for migrations and other session-level work.
"""

from __future__ import annotations

import psycopg

from .config import get_settings


def connect() -> psycopg.Connection:
    """Open a connection through Neon's pooler (PgBouncer, transaction mode).

    `prepare_threshold=None` turns off server-side prepared statements, which
    psycopg would otherwise create after a query repeats, and which are not
    safe across pooled backends.
    """
    return psycopg.connect(get_settings().database_url, prepare_threshold=None)


def connect_direct() -> psycopg.Connection:
    """Open a direct connection. Use for migrations, DDL, and extensions."""
    return psycopg.connect(get_settings().database_url_unpooled)
