"""Readers converting native coding-agent transcripts into NormalizedSession."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sqlite3
import subprocess
from contextlib import contextmanager
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Any, Iterator

from .types import NormalizedSession, Turn

SUFFIXES = (".jsonl", ".jsonl.gz", ".jsonl.zst")
DEFAULT_MAX_MIB = 64

SOURCES = ("claude", "omp", "pi", "codex", "agy", "opencode", "archive")


class OversizedFileError(ValueError):
    pass


def default_source_paths(home: Path | None = None) -> dict[str, list[Path]]:
    home = home or Path.home()
    return {
        "claude": [home / ".claude" / "projects"],
        "omp": [home / ".omp" / "agent" / "sessions"],
        "pi": [home / ".pi" / "agent" / "sessions"],
        "codex": [home / ".codex" / "sessions", home / ".codex" / "archived_sessions"],
        "agy": [home / ".gemini" / "antigravity-cli" / "brain"],
        "opencode": [home / ".local" / "share" / "opencode" / "opencode.db"],
        "archive": [
            home / ".herdr-pad" / "songe" / "conversation-archive",
            home / "projects" / "ron" / "claude-export-20261103",
        ],
    }


def parse_timestamp(value: Any) -> float:
    if isinstance(value, (float, int)) and isfinite(value):
        if value >= 100_000_000_000:
            return max(0.0, float(value) / 1000.0)
        return max(0.0, float(value))
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                return max(0.0, parsed.timestamp())
        except (ValueError, OverflowError):
            pass
    return 0.0


def visible_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in {"text", "input_text", "output_text"}:
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _blocks(content: Any) -> Iterator[dict[str, Any]]:
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                yield part


def _make_call(call_id: Any, name: Any, arguments: Any) -> dict[str, Any] | None:
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
        return None
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _make_assistant(content: str = "", calls: list[dict[str, Any]] | tuple = ()) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    valid_calls = [c for c in calls if c]
    if valid_calls:
        msg["tool_calls"] = valid_calls
    return msg


def _make_tool(call_id: Any, content: Any, failed: bool = False) -> dict[str, Any] | None:
    if not isinstance(call_id, str) or not call_id:
        return None
    if isinstance(content, dict):
        body = json.dumps(content, ensure_ascii=False)
    else:
        body = visible_text(content)
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": ("Tool error: " if failed else "") + body,
    }


def _follow_branch(
    rows: list[dict[str, Any]], key: str, parent: str, leaf: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    if not rows or not all(isinstance(row.get(key), str) for row in rows):
        return rows
    indexed = {row[key]: row for row in rows}
    selected = []
    seen: set[str] = set()
    row = leaf or rows[-1]
    while row is not None and row[key] not in seen:
        selected.append(row)
        seen.add(row[key])
        row = indexed.get(row.get(parent))
    return list(reversed(selected))


@contextmanager
def _open_stream(path: Path):
    if path.name.endswith(".zst"):
        zstd = shutil.which("zstd")
        if zstd is None:
            raise OSError("zstd is required to read .zst files")
        with subprocess.Popen(
            [zstd, "-dc", "--", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as proc:
            try:
                yield proc.stdout
            except BaseException:
                proc.terminate()
                raise
            if proc.wait():
                raise OSError(f"zstd failed on {path}")
    else:
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rb") as stream:
            yield stream


def read_jsonl_rows(path: Path, max_bytes: int = DEFAULT_MAX_MIB * 1024 * 1024) -> list[dict[str, Any]]:
    remaining = max_bytes
    rows: list[dict[str, Any]] = []
    with _open_stream(path) as stream:
        while line := stream.readline(remaining + 1):
            remaining -= len(line)
            if remaining < 0:
                raise OversizedFileError(f"{path} exceeds {max_bytes} bytes")
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if isinstance(row, dict):
                rows.append(row)
    return rows


def read_claude_file(
    path: Path, max_bytes: int = DEFAULT_MAX_MIB * 1024 * 1024
) -> NormalizedSession | None:
    rows = read_jsonl_rows(path, max_bytes=max_bytes)

    def visible(row: dict[str, Any]) -> bool:
        return (
            row.get("type") in {"user", "assistant"}
            and not row.get("isMeta")
            and isinstance(row.get("message"), dict)
        )

    rows = [r for r in rows if not r.get("isSidechain")]
    turns = [r for r in rows if visible(r)]
    if not turns:
        return None
    session_id = next(
        (r["sessionId"] for r in turns if isinstance(r.get("sessionId"), str)), path.stem
    )
    if all(isinstance(r.get("uuid"), str) for r in turns):
        tree = [r for r in rows if isinstance(r.get("uuid"), str)]
        turns = [r for r in _follow_branch(tree, "uuid", "parentUuid", turns[-1]) if visible(r)]

    messages: list[Turn] = []
    previous_id: str | None = None
    last_model = ""
    empty_turns = 0

    for row in turns:
        msg = row["message"]
        ts = parse_timestamp(row.get("timestamp"))
        content = msg.get("content")
        body = visible_text(content)
        if row["type"] == "assistant":
            model = msg.get("model") if isinstance(msg.get("model"), str) else ""
            if model == "<synthetic>":
                continue
            if model:
                last_model = model
            calls = [
                c
                for p in _blocks(content)
                if p.get("type") == "tool_use"
                and (c := _make_call(p.get("id"), p.get("name"), p.get("input")))
            ]
            action = _make_assistant(body, calls)
            if not body and "tool_calls" not in action:
                empty_turns += 1
                continue
            message_id = msg.get("id")
            if message_id and message_id == previous_id and messages:
                orig = messages[-1].message
                if body and body != orig["content"]:
                    orig["content"] = "\n".join(filter(None, (orig["content"], body)))
                saved = {item["id"]: item for item in orig.get("tool_calls", [])}
                saved.update((item["id"], item) for item in action.get("tool_calls", []))
                if saved:
                    orig["tool_calls"] = list(saved.values())
            else:
                messages.append(Turn(timestamp=ts, message=action, model=model or last_model))
            previous_id = message_id
        else:
            previous_id = None
            for part in _blocks(content):
                if part.get("type") == "tool_result":
                    res = _make_tool(
                        part.get("tool_use_id"), part.get("content"), bool(part.get("is_error"))
                    )
                    if res:
                        messages.append(Turn(timestamp=ts, message=res))
            if body:
                messages.append(Turn(timestamp=ts, message={"role": "user", "content": body}))

    if not messages:
        return None
    return NormalizedSession(
        source="claude",
        session_id=session_id,
        source_model=last_model or "claude-unknown",
        origin_path=str(path),
        messages=messages,
        empty_turns=empty_turns,
    )


def read_pi_file(
    path: Path, source: str = "pi", max_bytes: int = DEFAULT_MAX_MIB * 1024 * 1024
) -> NormalizedSession | None:
    rows = read_jsonl_rows(path, max_bytes=max_bytes)
    session_id = next(
        (r.get("id") for r in rows if r.get("type") == "session" and isinstance(r.get("id"), str)),
        path.stem,
    )
    entries = [r for r in rows if r.get("type") != "session" and isinstance(r.get("id"), str)]
    messages: list[Turn] = []
    last_model = ""
    empty_turns = 0
    interrupted_turns = 0

    for row in _follow_branch(entries, "id", "parentId"):
        msg = row.get("message")
        if row.get("type") != "message" or not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        body = visible_text(content)
        ts = parse_timestamp(row.get("timestamp")) or parse_timestamp(msg.get("timestamp"))
        if role == "assistant":
            if msg.get("stopReason") in {"error", "aborted"}:
                interrupted_turns += 1
                continue
            model = msg.get("model") if isinstance(msg.get("model"), str) else ""
            if model:
                last_model = model
            calls = [
                c
                for p in _blocks(content)
                if p.get("type") == "toolCall"
                and (c := _make_call(p.get("id"), p.get("name"), p.get("arguments")))
            ]
            action = _make_assistant(body, calls)
            if not body and "tool_calls" not in action:
                empty_turns += 1
                continue
            messages.append(Turn(timestamp=ts, message=action, model=model or last_model))
        elif role == "toolResult":
            res = _make_tool(msg.get("toolCallId"), content, bool(msg.get("isError")))
            if res:
                messages.append(Turn(timestamp=ts, message=res))
        elif role == "user" and body:
            messages.append(Turn(timestamp=ts, message={"role": "user", "content": body}))

    if not messages:
        return None
    return NormalizedSession(
        source=source,
        session_id=session_id,
        source_model=last_model or f"{source}-unknown",
        origin_path=str(path),
        messages=messages,
        empty_turns=empty_turns,
        interrupted_turns=interrupted_turns,
    )


def read_codex_file(
    path: Path, max_bytes: int = DEFAULT_MAX_MIB * 1024 * 1024
) -> NormalizedSession | None:
    rows = read_jsonl_rows(path, max_bytes=max_bytes)
    session_id = path.stem
    last_model = ""
    messages: list[Turn] = []

    for row in rows:
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        rtype = row.get("type")
        if rtype == "session_meta":
            if isinstance(payload.get("id"), str):
                session_id = payload["id"]
            if isinstance(payload.get("model"), str) and payload["model"]:
                last_model = payload["model"]
            continue
        if rtype == "turn_context":
            if isinstance(payload.get("model"), str) and payload["model"]:
                last_model = payload["model"]
            continue
        if rtype != "response_item":
            continue
        kind = payload.get("type")
        value: dict[str, Any] | None = None
        if kind == "message":
            role = payload.get("role")
            content = visible_text(payload.get("content"))
            if role not in {"user", "assistant"} or not content:
                continue
            if role == "user" and content.strip().startswith(
                ("<environment_context>", "<permissions instructions>")
            ):
                continue
            value = {"role": role, "content": content}
        elif kind in {"function_call", "custom_tool_call"}:
            inv = _make_call(
                payload.get("call_id"),
                payload.get("name"),
                payload.get("arguments", payload.get("input")),
            )
            if not inv:
                continue
            value = _make_assistant(calls=[inv])
        elif kind in {"function_call_output", "custom_tool_call_output"}:
            value = _make_tool(payload.get("call_id"), payload.get("output"))
            if not value:
                continue
        else:
            continue

        ts = parse_timestamp(row.get("timestamp"))
        if messages and value["role"] == messages[-1].message["role"] == "assistant":
            prev = messages[-1].message
            prev["content"] = "\n".join(filter(None, (prev["content"], value["content"])))
            if value.get("tool_calls"):
                prev.setdefault("tool_calls", []).extend(value["tool_calls"])
        else:
            messages.append(
                Turn(timestamp=ts, message=value, model=last_model if value["role"] == "assistant" else "")
            )

    if not messages:
        return None
    return NormalizedSession(
        source="codex",
        session_id=session_id,
        source_model=last_model or "codex-unknown",
        origin_path=str(path),
        messages=messages,
    )


def _clean_agy_user_text(text: str) -> str:
    start = text.find("<USER_REQUEST>")
    end = text.find("</USER_REQUEST>")
    if start != -1 and end != -1 and end > start:
        return text[start + len("<USER_REQUEST>") : end].strip()
    return text.strip()


def read_agy_file(
    path: Path, max_bytes: int = DEFAULT_MAX_MIB * 1024 * 1024
) -> NormalizedSession | None:
    rows = read_jsonl_rows(path, max_bytes=max_bytes)
    # Path shape: ~/.gemini/antigravity-cli/brain/<conv-id>/.system_generated/logs/transcript.jsonl
    session_id = path.parent.parent.parent.name if path.parent.name == "logs" else path.stem
    messages: list[Turn] = []
    pending_call_ids: list[str] = []
    last_model = ""
    empty_turns = 0
    interrupted_turns = 0

    for idx, row in enumerate(rows):
        ts = parse_timestamp(row.get("created_at") or row.get("timestamp"))
        step_type = row.get("type")
        status = row.get("status")
        if status in {"CANCELLED", "ERROR", "FAILED"}:
            interrupted_turns += 1
        if step_type == "USER_INPUT":
            text = _clean_agy_user_text(str(row.get("content") or ""))
            if text:
                pending_call_ids.clear()
                messages.append(Turn(timestamp=ts, message={"role": "user", "content": text}))
        elif step_type == "PLANNER_RESPONSE":
            model = row.get("model") if isinstance(row.get("model"), str) else ""
            if model:
                last_model = model
            text = str(row.get("content") or "").strip()
            raw_calls = row.get("tool_calls") or []
            calls = []
            pending_call_ids = []
            for tc_i, tc in enumerate(raw_calls):
                if not isinstance(tc, dict):
                    continue
                cid = f"agy_{row.get('step_index', idx)}_{tc_i}"
                c = _make_call(cid, tc.get("name"), tc.get("args", tc.get("arguments", {})))
                if c:
                    calls.append(c)
                    pending_call_ids.append(cid)
            action = _make_assistant(text, calls)
            if not text and "tool_calls" not in action:
                empty_turns += 1
                continue
            messages.append(Turn(timestamp=ts, message=action, model=model or last_model))
        elif step_type == "GENERIC" and pending_call_ids:
            cid = pending_call_ids.pop(0)
            content = str(row.get("content") or "")
            res = _make_tool(cid, content, failed=(status in {"ERROR", "FAILED"}))
            if res:
                messages.append(Turn(timestamp=ts, message=res))

    if not messages:
        return None
    return NormalizedSession(
        source="agy",
        session_id=session_id,
        source_model=last_model or "agy-unknown",
        origin_path=str(path),
        messages=messages,
        empty_turns=empty_turns,
        interrupted_turns=interrupted_turns,
    )


def read_opencode_db(db_path: Path, limit: int | None = None) -> Iterator[NormalizedSession]:
    """Read sessions from OpenCode's SQLite DB strictly read-only."""
    if not db_path.exists():
        return
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        query = "SELECT id, title, model, time_created FROM session ORDER BY time_created ASC"
        if limit is not None:
            query += f" LIMIT {int(limit)}"
        sessions_rows = conn.execute(query).fetchall()
        for srow in sessions_rows:
            sid = srow["id"]
            session_model = srow["model"] or ""
            msg_rows = conn.execute(
                "SELECT id, time_created, data FROM message WHERE session_id = ? ORDER BY time_created ASC, id ASC",
                (sid,),
            ).fetchall()
            if not msg_rows:
                continue
            part_rows = conn.execute(
                "SELECT message_id, time_created, data FROM part WHERE session_id = ? ORDER BY time_created ASC, id ASC",
                (sid,),
            ).fetchall()
            parts_by_msg: dict[str, list[tuple[float, dict[str, Any]]]] = {}
            for prow in part_rows:
                try:
                    pdata = json.loads(prow["data"])
                except ValueError:
                    continue
                if isinstance(pdata, dict):
                    parts_by_msg.setdefault(prow["message_id"], []).append(
                        (parse_timestamp(prow["time_created"]), pdata)
                    )

            messages: list[Turn] = []
            last_model = session_model
            empty_turns = 0

            for mrow in msg_rows:
                try:
                    mdata = json.loads(mrow["data"])
                except ValueError:
                    continue
                if not isinstance(mdata, dict):
                    continue
                role = mdata.get("role")
                ts = parse_timestamp(mrow["time_created"])
                model_obj = mdata.get("model")
                if isinstance(model_obj, dict):
                    mid = model_obj.get("modelID") or ""
                    pid = model_obj.get("providerID") or ""
                    if mid:
                        last_model = f"{pid}/{mid}" if pid else mid
                elif isinstance(mdata.get("modelID"), str) and mdata["modelID"]:
                    pid = mdata.get("providerID") or ""
                    last_model = f"{pid}/{mdata['modelID']}" if pid else mdata["modelID"]

                mparts = parts_by_msg.get(mrow["id"], [])
                if role == "user":
                    texts = [
                        p.get("text", "")
                        for _, p in mparts
                        if p.get("type") == "text" and isinstance(p.get("text"), str)
                    ]
                    body = "\n".join(t for t in texts if t).strip()
                    if body:
                        messages.append(Turn(timestamp=ts, message={"role": "user", "content": body}))
                elif role == "assistant":
                    text_buf: list[str] = []
                    tool_results_after: list[Turn] = []
                    calls: list[dict[str, Any]] = []
                    for pts, p in mparts:
                        ptype = p.get("type")
                        if ptype == "text" and isinstance(p.get("text"), str):
                            if calls:
                                # Flush prior tool call batch + results before trailing text
                                messages.append(
                                    Turn(
                                        timestamp=ts,
                                        message=_make_assistant("\n".join(text_buf).strip(), calls),
                                        model=last_model,
                                    )
                                )
                                messages.extend(tool_results_after)
                                text_buf, calls, tool_results_after = [], [], []
                            text_buf.append(p["text"])
                        elif ptype == "tool":
                            state = p.get("state") if isinstance(p.get("state"), dict) else {}
                            cid = p.get("callID") or f"oc_{mrow['id']}_{len(calls)}"
                            c = _make_call(cid, p.get("tool"), state.get("input", {}))
                            if c:
                                calls.append(c)
                                status = state.get("status")
                                failed = status == "error"
                                output = state.get("error") if failed else state.get("output", "")
                                res = _make_tool(cid, str(output or ""), failed=failed)
                                if res:
                                    tool_results_after.append(Turn(timestamp=pts or ts, message=res))
                    body = "\n".join(text_buf).strip()
                    if body or calls:
                        messages.append(
                            Turn(
                                timestamp=ts,
                                message=_make_assistant(body, calls),
                                model=last_model,
                            )
                        )
                        messages.extend(tool_results_after)
                    else:
                        empty_turns += 1

            if messages:
                yield NormalizedSession(
                    source="opencode",
                    session_id=sid,
                    source_model=last_model or "opencode-unknown",
                    origin_path=str(db_path),
                    messages=messages,
                    title=str(srow["title"] or ""),
                    empty_turns=empty_turns,
                )
    finally:
        conn.close()


def read_archive_dir(root: Path, limit: int | None = None) -> Iterator[NormalizedSession]:
    """Read Dot (raw/room_messages.jsonl + increments), Claude archive, and claude.ai exports."""
    if not root.exists():
        return
    emitted = 0

    # 1. Dot room messages (raw/room_messages.jsonl + raw/increments/**/room_messages.jsonl)
    dot_files = []
    if (root / "raw" / "room_messages.jsonl").is_file():
        dot_files.append(root / "raw" / "room_messages.jsonl")
    if (root / "raw" / "increments").is_dir():
        dot_files.extend(sorted((root / "raw" / "increments").rglob("room_messages.jsonl")))
    if dot_files:
        by_room: dict[str, dict[str, dict[str, Any]]] = {}
        for df in dot_files:
            try:
                rows = read_jsonl_rows(df)
            except (OSError, ValueError):
                continue
            for row in rows:
                eid = row.get("event_id") or row.get("message_id")
                text = row.get("text")
                if not isinstance(eid, str) or not isinstance(text, str) or not text.strip():
                    continue
                if row.get("text_unavailable") or row.get("deleted_at"):
                    continue
                room = str(row.get("room_id") or "dot-main")
                by_room.setdefault(room, {})[eid] = row
        for room, events in sorted(by_room.items()):
            ordered = sorted(
                events.values(),
                key=lambda r: (parse_timestamp(r.get("sent_at")), str(r.get("event_id", ""))),
            )
            turns: list[Turn] = []
            for row in ordered:
                author = str(row.get("author") or "").lower()
                role = "user" if author in {"user", "ronald", "human"} else "assistant"
                ts = parse_timestamp(row.get("sent_at"))
                msg = {"role": role, "content": row["text"]}
                if turns and turns[-1].message["role"] == role:
                    turns[-1].message["content"] += "\n\n" + row["text"]
                else:
                    turns.append(Turn(timestamp=ts, message=msg, model="dot" if role == "assistant" else ""))
            if turns:
                yield NormalizedSession(
                    source="archive",
                    session_id=f"dot:{room}",
                    source_model="dot",
                    origin_path=str(root / "raw"),
                    messages=turns,
                )
                emitted += 1
                if limit is not None and emitted >= limit:
                    return

    # 2. Claude Duet / Code archive increments (claude/increments/**/records.jsonl)
    claude_inc = root / "claude" / "increments"
    if claude_inc.is_dir():
        by_channel: dict[str, dict[str, dict[str, Any]]] = {}
        for rf in sorted(claude_inc.rglob("records.jsonl")):
            try:
                rows = read_jsonl_rows(rf)
            except (OSError, ValueError):
                continue
            for row in rows:
                eid = row.get("event_id")
                text = row.get("text")
                if not isinstance(eid, str) or not isinstance(text, str) or not text.strip():
                    continue
                chan = str(
                    row.get("thread_id")
                    or row.get("session_id")
                    or row.get("channel_id")
                    or "claude-main"
                )
                by_channel.setdefault(chan, {})[eid] = row
        for chan, events in sorted(by_channel.items()):
            ordered = sorted(
                events.values(),
                key=lambda r: (
                    parse_timestamp(r.get("created_at") or r.get("timestamp")),
                    str(r.get("event_id", "")),
                ),
            )
            turns = []
            for row in ordered:
                author = str(row.get("author") or row.get("role") or "").lower()
                role = "user" if author in {"user", "human", "ronald"} else "assistant"
                ts = parse_timestamp(row.get("created_at") or row.get("timestamp"))
                msg = {"role": role, "content": row["text"]}
                if turns and turns[-1].message["role"] == role:
                    turns[-1].message["content"] += "\n\n" + row["text"]
                else:
                    turns.append(
                        Turn(
                            timestamp=ts,
                            message=msg,
                            model="claude-archive" if role == "assistant" else "",
                        )
                    )
            if turns:
                yield NormalizedSession(
                    source="archive",
                    session_id=f"claude-archive:{chan}",
                    source_model="claude-archive",
                    origin_path=str(claude_inc),
                    messages=turns,
                )
                emitted += 1
                if limit is not None and emitted >= limit:
                    return

    # 3. Claude.ai web export (conversations/conversations.json)
    conv_json = root / "conversations" / "conversations.json"
    if conv_json.is_file():
        try:
            data = json.loads(conv_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = []
        if isinstance(data, list):
            for conv in data:
                if not isinstance(conv, dict):
                    continue
                cid = str(conv.get("uuid") or conv.get("id") or "")
                chat_msgs = conv.get("chat_messages") or []
                if not cid or not isinstance(chat_msgs, list):
                    continue
                turns = []
                for cm in chat_msgs:
                    if not isinstance(cm, dict):
                        continue
                    sender = str(cm.get("sender") or "").lower()
                    role = "user" if sender == "human" else "assistant"
                    text = cm.get("text")
                    if not isinstance(text, str) or not text.strip():
                        text = visible_text(cm.get("content"))
                    if not text.strip():
                        continue
                    ts = parse_timestamp(cm.get("created_at"))
                    if turns and turns[-1].message["role"] == role:
                        turns[-1].message["content"] += "\n\n" + text
                    else:
                        turns.append(
                            Turn(
                                timestamp=ts,
                                message={"role": role, "content": text},
                                model="claude.ai" if role == "assistant" else "",
                            )
                        )
                if turns:
                    yield NormalizedSession(
                        source="archive",
                        session_id=f"claude.ai:{cid}",
                        source_model="claude.ai",
                        origin_path=str(conv_json),
                        messages=turns,
                        title=str(conv.get("name") or ""),
                    )
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        return


def discover_files(roots: list[Path], *, filename: str | None = None) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            if root not in seen:
                seen.add(root)
                found.append(root)
            continue
        for dirpath, dirs, names in os.walk(root, followlinks=False):
            dirs.sort()
            for name in sorted(names):
                if filename is not None:
                    if name != filename:
                        continue
                elif not name.endswith(SUFFIXES):
                    continue
                p = Path(dirpath) / name
                if not p.is_symlink() and p.is_file() and p not in seen:
                    seen.add(p)
                    found.append(p)
    return found
