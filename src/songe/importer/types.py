"""Core data structures, secret-redaction counting, and tool-schema synthesis."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from ..redact import redact_secrets


@dataclass
class Turn:
    timestamp: float
    message: dict[str, Any]
    model: str = ""


@dataclass
class NormalizedSession:
    source: str
    session_id: str
    source_model: str
    origin_path: str
    messages: list[Turn] = field(default_factory=list)
    host: str = ""
    title: str = ""
    empty_turns: int = 0
    interrupted_turns: int = 0


@dataclass
class SourceStats:
    files_scanned: int = 0
    sessions: int = 0
    assistant_turns: int = 0
    exchanges_written: int = 0
    exchanges_skipped_duplicate: int = 0
    redaction_hits: int = 0
    parse_errors: int = 0
    oversized_skipped: int = 0
    empty_turns: int = 0
    interrupted_turns: int = 0
    truncated_sessions: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "files_scanned": self.files_scanned,
            "sessions": self.sessions,
            "assistant_turns": self.assistant_turns,
            "exchanges_written": self.exchanges_written,
            "exchanges_skipped_duplicate": self.exchanges_skipped_duplicate,
            "redaction_hits": self.redaction_hits,
            "parse_errors": self.parse_errors,
            "oversized_skipped": self.oversized_skipped,
            "empty_turns": self.empty_turns,
            "interrupted_turns": self.interrupted_turns,
            "truncated_sessions": self.truncated_sessions,
        }


@dataclass
class ImportReport:
    dry_run: bool
    model: str
    host: str
    data_dir: str
    exchanges_written: int = 0
    exchanges_skipped_duplicate: int = 0
    redaction_hits: int = 0
    parse_errors: int = 0
    per_source: dict[str, SourceStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "model": self.model,
            "host": self.host,
            "data_dir": self.data_dir,
            "exchanges_written": self.exchanges_written,
            "exchanges_skipped_duplicate": self.exchanges_skipped_duplicate,
            "redaction_hits": self.redaction_hits,
            "parse_errors": self.parse_errors,
            "per_source": {k: v.to_dict() for k, v in self.per_source.items()},
        }


def redact_with_count(value: Any) -> tuple[Any, int]:
    """Recursively redact secrets in strings inside dicts/lists and count hits."""
    if isinstance(value, str):
        redacted = redact_secrets(value)
        hits = 1 if redacted != value else 0
        return redacted, hits
    if isinstance(value, list):
        out = []
        total = 0
        for item in value:
            r, h = redact_with_count(item)
            out.append(r)
            total += h
        return out, total
    if isinstance(value, dict):
        out = {}
        total = 0
        for k, v in value.items():
            r, h = redact_with_count(v)
            out[k] = r
            total += h
        return out, total
    return value, 0


def _json_schema_type(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return "string"


def synthesize_tool_schemas(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build minimal valid OpenAI function tool schemas from observed tool_calls.

    Songe validates assistant tool calls against request["tools"]; synthesizing
    permissive schemas from the session's observed calls prevents false
    static_invalid flags while preserving real tool names and argument keys.
    """
    props_by_tool: dict[str, dict[str, set[str]]] = {}
    for msg in messages:
        for tc in msg.get("tool_calls") or ():
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                continue
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                continue
            entry = props_by_tool.setdefault(name, {})
            raw_args = fn.get("arguments")
            parsed = None
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                except ValueError:
                    parsed = None
            elif isinstance(raw_args, dict):
                parsed = raw_args
            if isinstance(parsed, dict):
                for key, val in parsed.items():
                    if isinstance(key, str):
                        t = _json_schema_type(val)
                        s = entry.setdefault(key, set())
                        if t is not None:
                            s.add(t)
                        else:
                            s.add("null")

    tools = []
    for name in sorted(props_by_tool):
        properties = {}
        for key, types in sorted(props_by_tool[name].items()):
            if len(types) == 1:
                properties[key] = {"type": next(iter(types))}
            else:
                properties[key] = {}
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Imported tool {name}",
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "additionalProperties": True,
                    },
                },
            }
        )
    return tools


def stable_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
