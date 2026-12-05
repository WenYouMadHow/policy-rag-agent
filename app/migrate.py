"""Apply SQL migrations from migrations/ in filename order.

Run with: python -m app.migrate

Uses the direct connection, since migrations are DDL. Each file runs in one
transaction and is recorded in schema_migrations, so re-running is safe.
"""

from __future__ import annotations

from .config import ROOT
from .db import connect_direct

MIGRATIONS_DIR = ROOT / "migrations"


def main() -> None:
    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    with connect_direct() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " name text PRIMARY KEY,"
            " applied_at timestamptz NOT NULL DEFAULT now())"
        )
        conn.commit()
        applied = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}

        for path in files:
            if path.name in applied:
                print(f"skip   {path.name} (already applied)")
                continue
            sql = path.read_text(encoding="utf-8")
            with conn.transaction():
                conn.execute(sql)
                conn.execute(
                    "INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,)
                )
            print(f"apply  {path.name}")

    print("migrations up to date")


if __name__ == "__main__":
    main()
