#!/usr/bin/env python3
"""Cleanly re-import specified sources (e.g. agy, archive) after a reader/importer fix."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from songe.importer import run_import


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-import selected sources into canonical Songe store")
    parser.add_argument("--root", type=Path, default=Path("/srv/horde-ssd/songe-t3114"))
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--max-turns-per-session", type=int, default=300)
    args = parser.parse_args(argv)

    root = args.root
    data_dir = root / "songe-data"
    db_path = data_dir / "experience.sqlite3"
    sources_dir = root / "sources"

    # 1. Remove prior agy and archive rows so the fixed importer writes clean prefix-linked exchanges
    conn = sqlite3.connect(db_path, timeout=60)
    try:
        conn.execute("BEGIN IMMEDIATE")
        eids = [
            int(r[0])
            for r in conn.execute(
                "SELECT exchange_id FROM imported_exchanges WHERE source IN ('agy', 'archive')"
            )
        ]
        print(f"[reimport] Removing {len(eids):,} prior agy/archive exchanges...", flush=True)
        for i in range(0, len(eids), 1000):
            chunk = eids[i : i + 1000]
            ph = ",".join("?" for _ in chunk)
            conn.execute(f"DELETE FROM exchanges WHERE id IN ({ph})", chunk)
        conn.execute("DELETE FROM imported_exchanges WHERE source IN ('agy', 'archive')")
        conn.commit()
    finally:
        conn.close()

    # 2. Re-import agy and archive with fix 43af69f
    source_map = {
        "agy": [sources_dir / "agy"],
        "archive": [
            sources_dir / "archive" / "conversation-archive",
            sources_dir / "archive" / "claude-export",
        ],
    }
    report = run_import(
        data_dir=data_dir,
        sources=source_map,
        model=args.model,
        host="terminus",
        max_turns_per_session=args.max_turns_per_session,
    )
    out = root / "import-report-reimport-agy-archive.json"
    out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(
        f"[reimport] Done: {report.exchanges_written:,} written, "
        f"{report.redaction_hits:,} redactions, {report.parse_errors} errors -> {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
