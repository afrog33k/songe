"""Tests for `songe import` — retroactive & incremental transcript ingestion."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from songe import cli, steps
from songe.importer import run_import
from songe.importer.readers import (
    read_agy_file,
    read_archive_dir,
    read_claude_file,
    read_codex_file,
    read_opencode_db,
    read_pi_file,
)
from songe.log import Store


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_claude_reader_branching_redaction_and_model_tag(tmp_path: Path):
    session_file = _write_jsonl(
        tmp_path / "claude_session.jsonl",
        [
            {
                "type": "user",
                "uuid": "u1",
                "parentUuid": None,
                "sessionId": "sess-c1",
                "timestamp": "2026-12-10T10:00:00Z",
                "message": {"role": "user", "content": "Check key sk-secret1234567890abcdef"},
            },
            {
                "type": "assistant",
                "uuid": "a1",
                "parentUuid": "u1",
                "sessionId": "sess-c1",
                "timestamp": "2026-12-10T10:00:05Z",
                "message": {
                    "id": "msg_1",
                    "role": "assistant",
                    "model": "claude-opus-4-5",
                    "content": [
                        {"type": "text", "text": "Reading file now."},
                        {
                            "type": "tool_use",
                            "id": "tu_1",
                            "name": "Read",
                            "input": {"file_path": "/tmp/a.py"},
                        },
                    ],
                },
            },
            {
                "type": "user",
                "uuid": "u2",
                "parentUuid": "a1",
                "sessionId": "sess-c1",
                "timestamp": "2026-12-10T10:00:06Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_1",
                            "content": "error: file not found",
                            "is_error": True,
                        }
                    ],
                },
            },
            {
                "type": "assistant",
                "uuid": "a2",
                "parentUuid": "u2",
                "sessionId": "sess-c1",
                "timestamp": "2026-12-10T10:00:10Z",
                "message": {
                    "id": "msg_2",
                    "role": "assistant",
                    "model": "claude-opus-4-5",
                    "content": [{"type": "text", "text": "Sorry, that file is missing."}],
                },
            },
        ],
    )

    session = read_claude_file(session_file)
    assert session is not None
    assert session.source == "claude"
    assert session.session_id == "sess-c1"
    assert session.source_model == "claude-opus-4-5"
    assert len(session.messages) == 4
    assert session.messages[1].message["tool_calls"][0]["function"]["name"] == "Read"


def test_pi_and_omp_reader(tmp_path: Path):
    f = _write_jsonl(
        tmp_path / "pi_session.jsonl",
        [
            {"type": "session", "id": "pi-s1", "timestamp": "2026-12-10T11:00:00Z"},
            {
                "type": "message",
                "id": "m1",
                "parentId": None,
                "timestamp": "2026-12-10T11:00:01Z",
                "message": {"role": "user", "content": "Run tests"},
            },
            {
                "type": "message",
                "id": "m2",
                "parentId": "m1",
                "timestamp": "2026-12-10T11:00:02Z",
                "message": {
                    "role": "assistant",
                    "model": "qwen4-35b-a3b",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "tc1",
                            "name": "bash",
                            "arguments": {"command": "pytest"},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "m3",
                "parentId": "m2",
                "timestamp": "2026-12-10T11:00:03Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc1",
                    "content": "1 passed",
                    "isError": False,
                },
            },
            {
                "type": "message",
                "id": "m4",
                "parentId": "m3",
                "timestamp": "2026-12-10T11:00:04Z",
                "message": {
                    "role": "assistant",
                    "model": "qwen4-35b-a3b",
                    "stopReason": "stop",
                    "content": "All green.",
                },
            },
        ],
    )
    session = read_pi_file(f, source="omp")
    assert session is not None
    assert session.source == "omp"
    assert session.session_id == "pi-s1"
    assert session.source_model == "qwen4-35b-a3b"
    assert len(session.messages) == 4


def test_codex_reader(tmp_path: Path):
    f = _write_jsonl(
        tmp_path / "codex_session.jsonl",
        [
            {
                "type": "session_meta",
                "timestamp": "2026-12-10T12:00:00Z",
                "payload": {"id": "cx-1", "model": "gpt-5.3-codex"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-10T12:00:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "List files"}],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-10T12:00:02Z",
                "payload": {
                    "type": "function_call",
                    "call_id": "fc1",
                    "name": "shell",
                    "arguments": '{"cmd": "ls"}',
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-10T12:00:03Z",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "fc1",
                    "output": "a.py\nb.py",
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-10T12:00:04Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Found a.py and b.py."}],
                },
            },
        ],
    )
    session = read_codex_file(f)
    assert session is not None
    assert session.source == "codex"
    assert session.session_id == "cx-1"
    assert session.source_model == "gpt-5.3-codex"
    assert len(session.messages) == 4


def test_agy_reader(tmp_path: Path):
    conv_dir = tmp_path / "abc-123" / ".system_generated" / "logs"
    f = _write_jsonl(
        conv_dir / "transcript.jsonl",
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "created_at": "2026-12-14T16:48:01Z",
                "content": "<USER_REQUEST>\nRead BRIEF.md\n</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-12-14T16:48:02Z",
                "model": "gemini-4-neon-medium",
                "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/BRIEF.md"}}],
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-14T16:48:03Z",
                "content": "1: # BRIEF",
            },
            {
                "step_index": 3,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-12-14T16:48:04Z",
                "model": "gemini-4-neon-medium",
                "content": "Done reading BRIEF.",
            },
        ],
    )
    session = read_agy_file(f)
    assert session is not None
    assert session.source == "agy"
    assert session.session_id == "abc-123"
    assert session.source_model == "gemini-4-neon-medium"
    assert len(session.messages) == 4
    assert session.messages[1].message["tool_calls"][0]["function"]["name"] == "read_file"
    assert session.messages[2].message["role"] == "tool"


def test_opencode_reader(tmp_path: Path):
    db_path = tmp_path / "opencode.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE session (id TEXT PRIMARY KEY, title TEXT, model TEXT, time_created INTEGER);
        CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT);
        CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT);
        """
    )
    conn.execute("INSERT INTO session VALUES ('oc-1', 'Test', 'glm-5.2', 1783117254000)")
    conn.execute(
        "INSERT INTO message VALUES ('m1', 'oc-1', 1783117254000, ?)",
        (json.dumps({"role": "user", "model": {"providerID": "zai", "modelID": "glm-5.2"}}),),
    )
    conn.execute(
        "INSERT INTO part VALUES ('p1', 'm1', 'oc-1', 1783117254000, ?)",
        (json.dumps({"type": "text", "text": "Check status"}),),
    )
    conn.execute(
        "INSERT INTO message VALUES ('m2', 'oc-1', 1783117255000, ?)",
        (json.dumps({"role": "assistant", "modelID": "glm-5.2", "providerID": "zai"}),),
    )
    conn.execute(
        "INSERT INTO part VALUES ('p2', 'm2', 'oc-1', 1783117255000, ?)",
        (
            json.dumps(
                {
                    "type": "tool",
                    "tool": "bash",
                    "callID": "call_1",
                    "state": {"status": "completed", "input": {"cmd": "git status"}, "output": "clean"},
                }
            ),
        ),
    )
    conn.execute(
        "INSERT INTO part VALUES ('p3', 'm2', 'oc-1', 1783117256000, ?)",
        (json.dumps({"type": "text", "text": "Working tree is clean."}),),
    )
    conn.commit()
    conn.close()

    sessions = list(read_opencode_db(db_path))
    assert len(sessions) == 1
    s = sessions[0]
    assert s.source == "opencode"
    assert s.session_id == "oc-1"
    assert "glm-5.2" in s.source_model
    # user -> assistant(tool_call) -> tool(result) -> assistant(text)
    assert len(s.messages) == 4


def test_archive_reader_dot_and_claude_duet(tmp_path: Path):
    archive_dir = tmp_path / "conversation-archive"
    _write_jsonl(
        archive_dir / "raw" / "room_messages.jsonl",
        [
            {
                "event_id": "room:1",
                "room_id": "room-dot-1",
                "author": "user",
                "sent_at": "2026-10-01T10:00:00Z",
                "text": "Plan my week",
            },
            {
                "event_id": "room:2",
                "room_id": "room-dot-1",
                "author": "aeon",
                "sent_at": "2026-10-01T10:00:10Z",
                "text": "Here is your plan.",
            },
        ],
    )
    _write_jsonl(
        archive_dir / "claude" / "increments" / "2026-10-29" / "records.jsonl",
        [
            {
                "event_id": "duet:c1:m1",
                "source": "duet_channel",
                "channel_id": "c1",
                "author": "user",
                "created_at": "2026-10-29T08:00:00Z",
                "text": "Summarize architecture",
            },
            {
                "event_id": "duet:c1:m2",
                "source": "duet_channel",
                "channel_id": "c1",
                "author": "assistant",
                "created_at": "2026-10-29T08:00:15Z",
                "text": "Summary complete.",
            },
        ],
    )
    sessions = list(read_archive_dir(archive_dir))
    assert len(sessions) == 2
    sources = {s.source_model for s in sessions}
    assert "dot" in sources
    assert "claude-archive" in sources


def test_end_to_end_import_idempotent_redacted_linked_and_sinks(tmp_path: Path):
    src_dir = tmp_path / "claude"
    _write_jsonl(
        src_dir / "s1.jsonl",
        [
            {
                "type": "user",
                "uuid": "u1",
                "parentUuid": None,
                "sessionId": "s1",
                "timestamp": "2026-12-10T10:00:00Z",
                "message": {"role": "user", "content": "Use token ghp_1234567890abcdefghij123456"},
            },
            {
                "type": "assistant",
                "uuid": "a1",
                "parentUuid": "u1",
                "sessionId": "s1",
                "timestamp": "2026-12-10T10:00:05Z",
                "message": {
                    "id": "m1",
                    "role": "assistant",
                    "model": "claude-opus-4-5",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest"}}
                    ],
                },
            },
            {
                "type": "user",
                "uuid": "u2",
                "parentUuid": "a1",
                "sessionId": "s1",
                "timestamp": "2026-12-10T10:00:06Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "exit_code: 1, error: failed", "is_error": True}],
                },
            },
            {
                "type": "assistant",
                "uuid": "a2",
                "parentUuid": "u2",
                "sessionId": "s1",
                "timestamp": "2026-12-10T10:00:10Z",
                "message": {
                    "id": "m2",
                    "role": "assistant",
                    "model": "claude-opus-4-5",
                    "content": [{"type": "text", "text": "Fixed the test failure."}],
                },
            },
            {
                "type": "user",
                "uuid": "u3",
                "parentUuid": "a2",
                "sessionId": "s1",
                "timestamp": "2026-12-10T10:00:15Z",
                "message": {"role": "user", "content": "Actually wrong, fix the import instead."},
            },
            {
                "type": "assistant",
                "uuid": "a3",
                "parentUuid": "u3",
                "sessionId": "s1",
                "timestamp": "2026-12-10T10:00:20Z",
                "message": {
                    "id": "m3",
                    "role": "assistant",
                    "model": "claude-opus-4-5",
                    "content": [{"type": "text", "text": "Updated the import."}],
                },
            },
        ],
    )

    data_dir = tmp_path / "songe-data"
    atif_dir = tmp_path / "atif-out"
    atel_out = tmp_path / "atel-events.jsonl"

    r1 = run_import(
        data_dir=data_dir,
        sources={"claude": [src_dir]},
        model="qwen4-35b-a3b",
        host="terminus",
        atif_dir=atif_dir,
        atel_out=atel_out,
    )
    assert r1.exchanges_written == 3
    assert r1.exchanges_skipped_duplicate == 0
    assert r1.redaction_hits >= 1

    # Verify Store.exchanges() is redacted, tagged, and links cleanly in steps.extract()
    store = Store(data_dir)
    exchanges = store.exchanges()
    assert len(exchanges) == 3
    raw_dump = json.dumps(exchanges)
    assert "ghp_1234567890abcdefghij123456" not in raw_dump
    assert "[REDACTED]" in raw_dump
    assert exchanges[0]["request"]["metadata"]["songe_import"]["source"] == "claude"
    assert exchanges[0]["request"]["metadata"]["songe_import"]["source_model"] == "claude-opus-4-5"

    extracted = steps.extract(exchanges, public_model="qwen4-35b-a3b")
    assert len(extracted) == 3
    assert any(st.hindsight for st in extracted)
    assert all(st.signal != "static_invalid" for st in extracted)

    # Verify ATIF-v1.7 + Harbor index + Atel sinks
    assert (atif_dir / "run.json").exists()
    assert (atif_dir / "trials-0000.jsonl").exists()
    trajs = list(atif_dir.glob("*/agent/trajectory.json"))
    assert len(trajs) == 1
    traj = json.loads(trajs[0].read_text(encoding="utf-8"))
    assert traj["schema_version"] == "ATIF-v1.7"
    assert "ghp_1234567890abcdefghij123456" not in json.dumps(traj)
    assert atel_out.exists()
    assert len(atel_out.read_text(encoding="utf-8").strip().splitlines()) == 3

    # Verify idempotency on second run
    r2 = run_import(
        data_dir=data_dir,
        sources={"claude": [src_dir]},
        model="qwen4-35b-a3b",
        host="terminus",
    )
    assert r2.exchanges_written == 0
    assert r2.exchanges_skipped_duplicate == 3


def test_cli_import_dry_run_json(tmp_path: Path, capsys):
    src_dir = tmp_path / "pi"
    _write_jsonl(
        src_dir / "p1.jsonl",
        [
            {"type": "session", "id": "p1"},
            {"type": "message", "id": "1", "parentId": None, "message": {"role": "user", "content": "Hi"}},
            {"type": "message", "id": "2", "parentId": "1", "message": {"role": "assistant", "content": "Hello"}},
        ],
    )
    data_dir = tmp_path / "songe-cli-data"
    rc = cli.main(
        [
            "--data-dir",
            str(data_dir),
            "import",
            "--source",
            "pi",
            "--path",
            str(src_dir),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["per_source"]["pi"]["sessions"] == 1
    assert out["per_source"]["pi"]["assistant_turns"] == 1


def test_redact_partial_pem_header():
    from songe.redact import MARK, redact_secrets

    sample = "OLD MATCH: tests/node/session-reply.test.mjs\n-----BEGIN PRIVATE KEY\ntests/node/agent.test.mjs"
    redacted = redact_secrets(sample)
    assert "-----BEGIN PRIVATE KEY" not in redacted
    assert MARK in redacted


def test_leading_assistant_turn_does_not_break_prefix_linking(tmp_path: Path):
    """Sessions starting with an assistant message must drop it rather than poisoning prefix[0]."""
    archive_dir = tmp_path / "conv-archive"
    _write_jsonl(
        archive_dir / "raw" / "room_messages.jsonl",
        [
            {"event_id": "r0", "room_id": "room-1", "author": "aeon", "sent_at": "2026-10-01T09:59:00Z", "text": "Leading greeting"},
            {"event_id": "r1", "room_id": "room-1", "author": "user", "sent_at": "2026-10-01T10:00:00Z", "text": "Real question"},
            {"event_id": "r2", "room_id": "room-1", "author": "aeon", "sent_at": "2026-10-01T10:00:05Z", "text": "Real answer"},
            {"event_id": "r3", "room_id": "room-1", "author": "user", "sent_at": "2026-10-01T10:00:10Z", "text": "Actually wrong, fix it."},
            {"event_id": "r4", "room_id": "room-1", "author": "aeon", "sent_at": "2026-10-01T10:00:15Z", "text": "Fixed."},
        ],
    )
    data_dir = tmp_path / "songe-leading"
    report = run_import(data_dir=data_dir, sources={"archive": [archive_dir]}, model="qwen4-35b-a3b")
    assert report.exchanges_written == 2
    store = Store(data_dir)
    extracted = steps.extract(store.exchanges(), public_model="qwen4-35b-a3b")
    assert len(extracted) == 2
    assert all(st.retired_reason is None for st in extracted)
