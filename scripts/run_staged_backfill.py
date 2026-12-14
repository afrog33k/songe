#!/usr/bin/env python3
"""Run staged Terminus sources backfill on z840 into the canonical Songe store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from songe.importer import run_import


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill staged Terminus sources on z840")
    parser.add_argument("--root", type=Path, default=Path("/srv/horde-ssd/songe-t3114"))
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--max-turns-per-session", type=int, default=300)
    args = parser.parse_args(argv)

    root = args.root
    sources_dir = root / "sources"
    data_dir = root / "songe-data"
    atif_dir = root / "atif-data"
    atel_out = root / "atel-events.jsonl"

    source_map = {
        "pi": [sources_dir / "pi"],
        "archive": [
            sources_dir / "archive" / "conversation-archive",
            sources_dir / "archive" / "claude-export",
        ],
        "agy": [sources_dir / "agy"],
        "opencode": [sources_dir / "opencode" / "opencode.db"],
        "codex": [sources_dir / "codex" / "sessions", sources_dir / "codex" / "archived_sessions"],
        "omp": [sources_dir / "omp"],
    }

    report = run_import(
        data_dir=data_dir,
        sources=source_map,
        model=args.model,
        host="terminus",
        max_turns_per_session=args.max_turns_per_session,
        atif_dir=atif_dir,
        atel_out=atel_out,
    )
    out_path = root / "import-report-terminus-staged.json"
    out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({report.exchanges_written} written, {report.exchanges_skipped_duplicate} dupes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
