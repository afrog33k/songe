"""Sinks for normalized redacted sessions: Songe Store, ATIF-v1.7 + Harbor, Atel."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from ..log import Store
from .types import NormalizedSession, stable_digest

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"

_IMPORT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS imported_exchanges (
    import_key TEXT PRIMARY KEY,
    exchange_id INTEGER NOT NULL,
    source TEXT NOT NULL,
    source_model TEXT NOT NULL,
    session_id TEXT NOT NULL,
    host TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_imported_exchanges_source
    ON imported_exchanges(source, source_model);
"""


def _safe_dirname(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return cleaned[:96] or "session"


class SongeStoreSink:
    """Idempotent writer into Songe's experience.sqlite3 via Store.record()."""

    def __init__(self, store: Store):
        self.store = store
        self._pending_meta: list[tuple] = []
        with self.store.connect() as db:
            db.execute("PRAGMA synchronous=NORMAL")
            db.executescript(_IMPORT_TABLE_SQL)
            self._seen: set[str] = {
                row[0] for row in db.execute("SELECT import_key FROM imported_exchanges")
            }

    def flush(self) -> None:
        if not self._pending_meta:
            return
        with self.store.connect() as db:
            db.executemany(
                """
                INSERT OR IGNORE INTO imported_exchanges
                (import_key, exchange_id, source, source_model, session_id, host, created)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                self._pending_meta,
            )
        self._pending_meta.clear()

    def has_key(self, import_key: str) -> bool:
        return import_key in self._seen

    def write_exchange(
        self,
        *,
        import_key: str,
        model: str,
        prefix: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        action: dict[str, Any],
        timestamp: float,
        source: str,
        source_model: str,
        session_id: str,
        host: str,
    ) -> int | None:
        if import_key in self._seen:
            return None
        meta = {
            "key": import_key,
            "source": source,
            "source_model": source_model,
            "session_id": session_id,
            "host": host,
        }
        request: dict[str, Any] = {
            "model": model,
            "messages": prefix,
            "metadata": {"songe_import": meta},
        }
        if tools:
            request["tools"] = tools
        response = {
            "id": f"imp_{import_key[:24]}",
            "object": "chat.completion",
            "created": int(timestamp) if timestamp else int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": action,
                    "finish_reason": "tool_calls" if action.get("tool_calls") else "stop",
                }
            ],
        }
        exchange_id = self.store.record(
            CHAT_COMPLETIONS_PATH,
            request,
            response,
            status=200,
            complete=True,
            binding="",
            started=timestamp or None,
        )
        if exchange_id is not None:
            self._pending_meta.append(
                (
                    import_key,
                    exchange_id,
                    source,
                    source_model,
                    session_id,
                    host,
                    timestamp or time.time(),
                )
            )
            self._seen.add(import_key)
        return exchange_id


class AtifHarborSink:
    """Emit ATIF-v1.7 agent/trajectory.json + Harbor run.json & trials-0000.jsonl."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._trials: list[dict[str, Any]] = []
        self._run_id = f"songe-import-{int(time.time())}"

    def write_session(self, session: NormalizedSession, messages: list[dict[str, Any]], host: str) -> None:
        if not messages:
            return
        trial_id = f"{session.source}_{_safe_dirname(session.session_id)}_{stable_digest([session.source, session.session_id, host])[:8]}"
        trial_dir = self.root / trial_id / "agent"
        trial_dir.mkdir(parents=True, exist_ok=True)

        atif_steps = []
        for idx, msg in enumerate(messages):
            role = msg.get("role", "user")
            source = "user" if role == "user" else ("agent" if role == "assistant" else "system")
            step_obj: dict[str, Any] = {
                "step_id": idx + 1,
                "source": source,
                "message": msg.get("content") or "",
            }
            if role == "assistant":
                step_obj["model_name"] = session.source_model
                if msg.get("tool_calls"):
                    step_obj["tool_calls"] = [
                        {
                            "tool_call_id": tc.get("id", ""),
                            "function_name": tc.get("function", {}).get("name", ""),
                            "arguments": tc.get("function", {}).get("arguments", "{}"),
                        }
                        for tc in msg["tool_calls"]
                    ]
            elif role == "tool":
                step_obj["observation"] = {
                    "results": [
                        {
                            "source_call_id": msg.get("tool_call_id", ""),
                            "content": msg.get("content") or "",
                        }
                    ]
                }
            atif_steps.append(step_obj)

        trajectory = {
            "schema_version": "ATIF-v1.7",
            "session_id": session.session_id,
            "agent": {
                "name": session.source,
                "version": "imported",
                "model_name": session.source_model,
                "extra": {"host": host, "origin_path": session.origin_path},
            },
            "steps": atif_steps,
            "final_metrics": {
                "total_steps": len(atif_steps),
                "assistant_turns": sum(1 for m in messages if m.get("role") == "assistant"),
            },
        }
        (trial_dir / "trajectory.json").write_text(
            json.dumps(trajectory, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._trials.append(
            {
                "trial_id": trial_id,
                "task_id": session.session_id,
                "agent": session.source,
                "model": session.source_model,
                "host": host,
                "steps": len(atif_steps),
                "trajectory_path": f"{trial_id}/agent/trajectory.json",
            }
        )

    def finalize(self) -> None:
        run_meta = {
            "run_id": self._run_id,
            "schema_version": "harbor-index-v1",
            "created_at": time.time(),
            "trial_count": len(self._trials),
        }
        (self.root / "run.json").write_text(
            json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (self.root / "trials-0000.jsonl").open("w", encoding="utf-8") as fh:
            for item in self._trials:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")


class AtelSink:
    """Append redacted normalized assistant-turn events as JSONL for Atel."""

    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.out_path.open("a", encoding="utf-8")

    def write_event(
        self,
        *,
        import_key: str,
        timestamp: float,
        source: str,
        source_model: str,
        session_id: str,
        host: str,
        turn_index: int,
        action: dict[str, Any],
    ) -> None:
        event = {
            "schema": "atel.event/v1",
            "id": import_key,
            "timestamp": timestamp,
            "source": source,
            "model": source_model,
            "session_id": session_id,
            "host": host,
            "turn_index": turn_index,
            "tool_calls": [
                tc.get("function", {}).get("name", "") for tc in (action.get("tool_calls") or ())
            ],
            "has_text": bool(action.get("content")),
        }
        self._fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._fh.close()
