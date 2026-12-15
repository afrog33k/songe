#!/usr/bin/env python3
"""Incremental Songe sync from the canonical T-3122 agent-corpus store on z840.

Replaces one-off raw-log re-parsing (Ronald 01:35 EAT): calls `agent_index export
--since <watermark> --format openai --model qwen4-35b-a3b`, applies defense-in-depth
`songe.redact`, deduplicates via `imported_exchanges`, records into `songe.Store`,
and atomically advances the watermark file.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from songe.experience import Store
from songe.redact import MARK, redact_secrets_value


def _ensure_dedupe_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS imported_exchanges (
            import_key TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            session_id TEXT NOT NULL,
            imported_at REAL NOT NULL
        )
        """
    )
    conn.commit()


def ingest_openai_delta(
    delta_jsonl: Path,
    store_dir: Path,
    *,
    state_file: Path | None = None,
) -> dict[str, Any]:
    store_dir.mkdir(parents=True, exist_ok=True)
    store = Store(store_dir)
    db_path = store_dir / "experience.sqlite3"
    conn = sqlite3.connect(db_path)
    _ensure_dedupe_table(conn)

    watermark_before = 0
    if state_file and state_file.exists():
        watermark_before = int(json.loads(state_file.read_text(encoding="utf-8")).get("watermark", 0))

    max_wm = watermark_before
    seen = 0
    recorded = 0
    skipped_dup = 0
    skipped_invalid = 0
    redactions = 0

    with delta_jsonl.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            seen += 1
            rec = json.loads(raw)
            wm = int(rec.get("watermark_id", 0))
            if wm > max_wm:
                max_wm = wm

            import_key = str(rec.get("import_key") or "").strip()
            req = rec.get("request")
            resp = rec.get("response")
            if not import_key or not isinstance(req, dict) or not isinstance(resp, dict):
                skipped_invalid += 1
                continue

            row = conn.execute(
                "SELECT 1 FROM imported_exchanges WHERE import_key = ?", (import_key,)
            ).fetchone()
            if row is not None:
                skipped_dup += 1
                continue

            before_marks = json.dumps(req).count(MARK) + json.dumps(resp).count(MARK)
            red_req = redact_secrets_value(req)
            red_resp = redact_secrets_value(resp)
            after_marks = json.dumps(red_req).count(MARK) + json.dumps(red_resp).count(MARK)
            redactions += max(0, after_marks - before_marks)

            meta = (red_req.get("metadata") or {}).get("songe_import") or {}
            source = str(meta.get("source") or "corpus")
            session_id = str(meta.get("session_id") or "")
            ts = float(rec.get("timestamp") or 0.0)

            store.record("chat.completions", red_req, red_resp)
            conn.execute(
                "INSERT OR IGNORE INTO imported_exchanges (import_key, source, session_id, imported_at) VALUES (?, ?, ?, ?)",
                (import_key, source, session_id, ts),
            )
            recorded += 1

    conn.commit()
    conn.close()

    if state_file is not None:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"watermark": max_wm}, indent=2) + "\n", encoding="utf-8")
        tmp.replace(state_file)

    return {
        "watermark_before": watermark_before,
        "watermark_after": max_wm,
        "records_seen": seen,
        "recorded": recorded,
        "skipped_duplicate": skipped_dup,
        "skipped_invalid": skipped_invalid,
        "redactions": redactions,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Incremental Songe sync from T-3122 canonical agent-corpus")
    p.add_argument("--store-dir", type=Path, required=True, help="Songe data dir containing experience.sqlite3")
    p.add_argument("--state-file", type=Path, required=True, help="JSON file persisting last watermark")
    p.add_argument("--delta-jsonl", type=Path, default=None, help="Existing openai export JSONL (skips agent_index call)")
    p.add_argument("--corpus-db", type=Path, default=Path("/srv/horde-ssd/agent-corpus/corpus.sqlite3"))
    p.add_argument("--agent-index-python", type=Path, default=Path("/srv/horde-ssd/agent-corpus/.venv/bin/python"))
    p.add_argument("--model", default="qwen4-35b-a3b")
    args = p.parse_args(argv)

    delta_path = args.delta_jsonl
    if delta_path is None:
        wm = 0
        if args.state_file.exists():
            wm = int(json.loads(args.state_file.read_text(encoding="utf-8")).get("watermark", 0))
        delta_path = args.state_file.parent / "delta-exchanges.jsonl"
        cmd = [
            str(args.agent_index_python),
            "-m",
            "agent_index",
            "export",
            "--db",
            str(args.corpus_db),
            "--since",
            str(wm),
            "--format",
            "openai",
            "--model",
            args.model,
            "--out",
            str(delta_path),
        ]
        subprocess.run(cmd, check=True)

    summary = ingest_openai_delta(delta_path, args.store_dir, state_file=args.state_file)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
