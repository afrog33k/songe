"""Retroactive and incremental transcript importer for Songe (`songe import`)."""

from __future__ import annotations

import socket
import sys
from pathlib import Path
from typing import Iterable

from ..log import Store
from ..storage import private_dir
from .readers import (
    DEFAULT_MAX_MIB,
    SOURCES,
    OversizedFileError,
    default_source_paths,
    discover_files,
    read_agy_file,
    read_archive_dir,
    read_claude_file,
    read_codex_file,
    read_opencode_db,
    read_pi_file,
)
from .sinks import AtelSink, AtifHarborSink, SongeStoreSink
from .types import (
    ImportReport,
    NormalizedSession,
    SourceStats,
    redact_with_count,
    stable_digest,
    synthesize_tool_schemas,
)

__all__ = ["ImportReport", "SOURCES", "run_import"]


def _iter_source_sessions(
    source: str,
    paths: list[Path],
    stats: SourceStats,
    *,
    limit: int | None,
    max_bytes: int,
) -> Iterable[NormalizedSession]:
    if source == "opencode":
        emitted = 0
        for p in paths:
            db_file = p / "opencode.db" if p.is_dir() else p
            if not db_file.exists():
                continue
            stats.files_scanned += 1
            try:
                remaining = None if limit is None else max(0, limit - emitted)
                if remaining == 0:
                    break
                for sess in read_opencode_db(db_file, limit=remaining):
                    yield sess
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        return
            except Exception:
                stats.parse_errors += 1
        return

    if source == "archive":
        emitted = 0
        for p in paths:
            if not p.exists():
                continue
            stats.files_scanned += 1
            try:
                remaining = None if limit is None else max(0, limit - emitted)
                if remaining == 0:
                    break
                for sess in read_archive_dir(p, limit=remaining):
                    yield sess
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        return
            except Exception:
                stats.parse_errors += 1
        return

    filename = "transcript.jsonl" if source == "agy" else None
    files = discover_files(paths, filename=filename)
    if limit is not None:
        files = files[:limit]
    for path in files:
        stats.files_scanned += 1
        try:
            if source == "claude":
                sess = read_claude_file(path, max_bytes=max_bytes)
            elif source in {"pi", "omp"}:
                sess = read_pi_file(path, source=source, max_bytes=max_bytes)
            elif source == "codex":
                sess = read_codex_file(path, max_bytes=max_bytes)
            elif source == "agy":
                sess = read_agy_file(path, max_bytes=max_bytes)
            else:
                sess = None
        except OversizedFileError:
            stats.oversized_skipped += 1
            continue
        except Exception:
            stats.parse_errors += 1
            continue
        if sess is not None:
            yield sess


def run_import(
    *,
    data_dir: Path,
    sources: dict[str, list[Path]] | None = None,
    model: str = "qwen4-35b-a3b",
    host: str | None = None,
    limit: int | None = None,
    max_session_mib: int = DEFAULT_MAX_MIB,
    max_turns_per_session: int = 300,
    dry_run: bool = False,
    atif_dir: Path | None = None,
    atel_out: Path | None = None,
) -> ImportReport:
    """Import sessions from configured agent sources into Songe's Store (and optional sinks)."""
    resolved_host = host or socket.gethostname()
    resolved_sources = sources if sources is not None else default_source_paths()
    max_bytes = max(1, int(max_session_mib)) * 1024 * 1024

    report = ImportReport(
        dry_run=dry_run,
        model=model,
        host=resolved_host,
        data_dir=str(data_dir),
    )

    store_sink: SongeStoreSink | None = None
    atif_sink: AtifHarborSink | None = None
    atel_sink: AtelSink | None = None

    if not dry_run:
        store = Store(private_dir(data_dir))
        store_sink = SongeStoreSink(store)
        if atif_dir is not None:
            atif_sink = AtifHarborSink(atif_dir)
        if atel_out is not None:
            atel_sink = AtelSink(atel_out)

    try:
        for source_name, paths in resolved_sources.items():
            stats = report.per_source.setdefault(source_name, SourceStats())
            for sess in _iter_source_sessions(
                source_name, paths, stats, limit=limit, max_bytes=max_bytes
            ):
                stats.sessions += 1
                stats.empty_turns += sess.empty_turns
                stats.interrupted_turns += sess.interrupted_turns

                redacted_turns = []
                for turn in sess.messages:
                    redacted_msg, hits = redact_with_count(turn.message)
                    stats.redaction_hits += hits
                    report.redaction_hits += hits
                    redacted_turns.append((turn.timestamp, turn.model or sess.source_model, redacted_msg))

                all_messages = [m for _, _, m in redacted_turns]
                tools = synthesize_tool_schemas(all_messages)

                if atif_sink is not None:
                    atif_sink.write_session(sess, all_messages, resolved_host)

                prefix: list[dict] = []
                assistant_turn_idx = 0
                for ts, turn_model, msg in redacted_turns:
                    role = msg.get("role")
                    if not prefix and role != "user":
                        # Never seed prefix with an unrecorded leading assistant/tool turn;
                        # Songe's steps.extract() treats any prior assistant turn without a
                        # recorded exchange as an unlinked history and drops the session.
                        continue
                    if role == "assistant":
                        if max_turns_per_session > 0 and assistant_turn_idx >= max_turns_per_session:
                            stats.truncated_sessions += 1
                            break
                        stats.assistant_turns += 1
                        import_key = stable_digest(
                            [
                                source_name,
                                sess.session_id,
                                assistant_turn_idx,
                                prefix,
                                msg,
                            ]
                        )
                        if store_sink is not None:
                            written = store_sink.write_exchange(
                                import_key=import_key,
                                model=model,
                                prefix=list(prefix),
                                tools=tools,
                                action=msg,
                                timestamp=ts,
                                source=source_name,
                                source_model=turn_model,
                                session_id=sess.session_id,
                                host=resolved_host,
                            )
                            if written is None:
                                stats.exchanges_skipped_duplicate += 1
                                report.exchanges_skipped_duplicate += 1
                            else:
                                stats.exchanges_written += 1
                                report.exchanges_written += 1
                                if atel_sink is not None:
                                    atel_sink.write_event(
                                        import_key=import_key,
                                        timestamp=ts,
                                        source=source_name,
                                        source_model=turn_model,
                                        session_id=sess.session_id,
                                        host=resolved_host,
                                        turn_index=assistant_turn_idx,
                                        action=msg,
                                    )
                        assistant_turn_idx += 1
                    prefix.append(msg)
                if store_sink is not None:
                    store_sink.flush()
                if stats.sessions % 50 == 0:
                    print(
                        f"[songe import] {source_name}: {stats.sessions} sessions, "
                        f"{stats.exchanges_written} written, {stats.exchanges_skipped_duplicate} dupes",
                        file=sys.stderr,
                        flush=True,
                    )
            report.parse_errors += stats.parse_errors
    finally:
        if store_sink is not None:
            store_sink.flush()
        if atif_sink is not None:
            atif_sink.finalize()
        if atel_sink is not None:
            atel_sink.close()

    return report
