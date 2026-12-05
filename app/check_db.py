"""Read-only connectivity check. Run with: python -m app.check_db

Does not modify the database and does not print connection strings.
"""

from __future__ import annotations

from .db import connect, connect_direct


def main() -> None:
    for label, opener in (("pooled", connect), ("direct", connect_direct)):
        with opener() as conn, conn.cursor() as cur:
            cur.execute("select current_database(), version()")
            database, version = cur.fetchone()
            print(f"[{label}] connected to database '{database}'")
            print(f"[{label}] {version.split(',')[0]}")

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "select name, default_version, installed_version "
            "from pg_available_extensions where name in ('vector') order by name"
        )
        rows = cur.fetchall()
        if not rows:
            print("extension 'vector': not available on this server")
        for name, default_version, installed_version in rows:
            state = installed_version or "not installed"
            print(f"extension '{name}': available {default_version}, {state}")


if __name__ == "__main__":
    main()
