"""One-off: compare Langfuse session_id on traces vs Neon conversation_id."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from langfuse import get_client

from app.db import connect


def main() -> None:
    lf = get_client()
    from_start = datetime.now(timezone.utc) - timedelta(hours=12)
    resp = lf.api.observations.get_many(
        name="chat-turn",
        is_root_observation=True,
        fields="core,basic,io,metadata",
        from_start_time=from_start,
        limit=50,
    )

    rows: list[dict] = []
    for o in resp.data or []:
        trace_id = getattr(o, "trace_id", None) or getattr(o, "traceId", None)
        session_id = getattr(o, "session_id", None) or getattr(o, "sessionId", None)
        start = getattr(o, "start_time", None) or getattr(o, "startTime", None)
        raw_in = getattr(o, "input", None)
        if isinstance(raw_in, dict):
            inp = raw_in.get("question", raw_in)
        else:
            inp = raw_in
        inp_s = str(inp)
        if len(inp_s) > 100:
            inp_s = inp_s[:100] + "…"
        rows.append(
            {
                "trace_id": trace_id,
                "session_id": session_id,
                "start": str(start),
                "question": inp_s,
            }
        )

    rows.sort(key=lambda r: r["start"])
    print("=== Langfuse policy-ask roots (last 12h) ===")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))

    by_sess: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        key = r["session_id"] if r["session_id"] else "(no session_id)"
        by_sess[key].append(r["trace_id"] or "?")

    print("\n=== Grouped by session_id ===")
    for sid, tids in by_sess.items():
        print(f"  {sid}: {len(tids)} trace(s)")

    trace_ids = [r["trace_id"] for r in rows if r["trace_id"]]
    with connect() as conn:
        neon_rows = conn.execute(
            """
            SELECT m.trace_id::text, c.id::text AS conversation_id,
                   left(u.content, 80) AS question,
                   m.created_at
            FROM messages m
            JOIN conversations c ON c.id = m.conversation_id
            LEFT JOIN messages u ON u.conversation_id = m.conversation_id
              AND u.role = 'user'
              AND u.created_at <= m.created_at
            WHERE m.role = 'assistant'
            ORDER BY m.created_at DESC
            LIMIT 20
            """
        ).fetchall()

    print("\n=== Neon recent assistants (trace_id vs conversation_id) ===")
    for tr, conv, _q, ts in neon_rows:
        in_langfuse = tr in trace_ids if tr else False
        print(f"  {ts} conv={conv[:8]}… trace={tr} in_langfuse_list={in_langfuse}")

    # Cross-check: session in Langfuse should equal Neon conv for same trace
    print("\n=== Mismatch check (trace_id join) ===")
    by_trace = {r["trace_id"]: r for r in rows if r["trace_id"]}
    with connect() as conn:
        paired = conn.execute(
            """
            SELECT m.trace_id::text, c.id::text
            FROM messages m
            JOIN conversations c ON c.id = m.conversation_id
            WHERE m.trace_id IS NOT NULL
              AND m.created_at > now() - interval '12 hours'
            """
        ).fetchall()
    mismatches = 0
    for tr, conv in paired:
        lf_row = by_trace.get(tr)
        if not lf_row:
            continue
        lf_sess = lf_row["session_id"]
        if lf_sess and lf_sess != conv:
            mismatches += 1
            print(f"  MISMATCH trace={tr}: neon_conv={conv} langfuse_session={lf_sess}")
        if not lf_sess:
            print(f"  MISSING session on trace={tr} neon_conv={conv}")
    if mismatches == 0:
        print("  No neon conv != langfuse session when both set.")


if __name__ == "__main__":
    main()