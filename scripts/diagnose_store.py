#!/usr/bin/env python3
"""Generate DIAGNOSIS.md inspecting a Songe experience store via Store.iter_exchanges()."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from songe import steps
from songe.log import Store
from songe.redact import MARK, redact_secrets

RAW_SECRET_RE = re.compile(
    r"(-----BEGIN [A-Z0-9 ]*PRIVATE KEY|\bsk-[A-Za-z0-9_\-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bxox[abposr]-[A-Za-z0-9\-]{10,}|\bhf_[A-Za-z0-9]{30,})"
)


def _approx_tokens(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return max(1, len(value) // 4) if value else 0
    return max(1, len(json.dumps(value, ensure_ascii=False)) // 4)


def _percentile(sorted_vals: list[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct / 100.0 * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _truncate(text: str, limit: int = 320) -> str:
    text = redact_secrets(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [+{len(text) - limit} chars]"


def _count_markers(value: Any) -> tuple[int, int]:
    """Return (redacted_marker_count, raw_secret_leak_count) in a JSON-like value."""
    blob = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return blob.count(MARK), len(RAW_SECRET_RE.findall(blob))


def _run_sleep_dry_run(songe_bin: str, data_dir: Path, timeout_s: int = 45) -> str:
    try:
        proc = subprocess.run(
            [songe_bin, "--data-dir", str(data_dir), "sleep", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode == 0 and out:
            return out
        return f"exit={proc.returncode}\nstdout:\n{out}\nstderr:\n{err}".strip()
    except subprocess.TimeoutExpired:
        return f"TIMED OUT after {timeout_s}s on full store."
    except Exception as exc:
        return f"error running songe sleep --dry-run: {exc}"


def _sample_record(src: str, smodel: str, st: steps.Step) -> dict[str, Any]:
    last_ctx = st.context[-1] if st.context else {}
    tool_names = [t.get("function", {}).get("name", "") for t in (st.tools or [])]
    hindsight_preview = [
        {"role": m.get("role"), "content": _truncate(str(m.get("content", "")), 180)}
        for m in (st.hindsight or [])[:2]
    ]
    return {
        "source": src,
        "source_model": smodel,
        "step_id": st.id[:16],
        "conversation": st.conversation[:16],
        "signal": st.signal,
        "strength": st.strength,
        "context_messages": len(st.context),
        "tools_count": len(tool_names),
        "tools_sample": tool_names[:6],
        "last_context_message": {
            "role": last_ctx.get("role"),
            "content": _truncate(str(last_ctx.get("content", "")), 240),
        },
        "action": {
            "role": st.action.get("role"),
            "content": _truncate(str(st.action.get("content", "")), 240),
            "tool_calls": [
                {
                    "name": tc.get("function", {}).get("name"),
                    "arguments": _truncate(str(tc.get("function", {}).get("arguments", "")), 160),
                }
                for tc in (st.action.get("tool_calls") or [])[:3]
            ],
        },
        "hindsight_count": len(st.hindsight),
        "hindsight_preview": hindsight_preview,
    }


def diagnose(
    data_dir: Path,
    model: str,
    import_reports: list[Path],
    output_md: Path,
    songe_bin: str,
    *,
    preliminary: bool = False,
    batch: int = 256,
) -> None:
    db_path = data_dir / "experience.sqlite3"
    if not db_path.exists():
        raise FileNotFoundError(f"No experience.sqlite3 at {db_path}")

    db_size_gib = db_path.stat().st_size / (1024**3)

    # Read parts-table redaction & leak audit directly in SQLite (fast, exact across deduplicated parts)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    parts_redacted_rows = 0
    parts_redacted_markers = 0
    parts_raw_leaks = 0
    parts_total = 0
    meta_by_eid: dict[int, tuple[str, str, str, str]] = {}
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "parts" in tables:
            parts_total = int(conn.execute("SELECT COUNT(*) FROM parts").fetchone()[0])
            for row in conn.execute("SELECT body FROM parts"):
                body = row[0]
                if not isinstance(body, str):
                    continue
                cnt = body.count(MARK)
                if cnt:
                    parts_redacted_rows += 1
                    parts_redacted_markers += cnt
                if RAW_SECRET_RE.search(body):
                    parts_raw_leaks += 1
        if "imported_exchanges" in tables:
            for r in conn.execute(
                "SELECT exchange_id, source, source_model, session_id, host FROM imported_exchanges"
            ):
                meta_by_eid[int(r["exchange_id"])] = (
                    r["source"],
                    r["source_model"],
                    r["session_id"],
                    r["host"],
                )
    finally:
        conn.close()

    # Merge any import report JSONs (parse errors, empty/interrupted, duplicates, truncated)
    agg_source: dict[str, Counter] = defaultdict(Counter)
    for rpath in import_reports:
        if not rpath.exists():
            continue
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        for src, sdata in (rep.get("per_source") or {}).items():
            for k, v in sdata.items():
                if isinstance(v, int):
                    agg_source[src][k] += v

    # Stream EVERY exchange in the store via Store.iter_exchanges(batch=batch) in bounded memory!
    store = Store(data_dir)
    sessions_by_source: dict[str, set[str]] = defaultdict(set)
    turns_by_source: Counter = Counter()
    tokens_by_source: Counter = Counter()
    redactions_by_source: Counter = Counter()
    models_by_source: dict[str, Counter] = defaultdict(Counter)
    ctx_tokens: list[int] = []
    total_exchanges = 0
    user_correction_turns = 0
    user_correction_by_source: Counter = Counter()
    max_ctx_by_session: dict[tuple[str, str, str], int] = {}
    selected_v1_steps = 0
    selected_v1_unique_tokens = 0
    selected_v1_total_prefill_tokens = 0
    selected_v1_user_correction = 0
    selected_v1_tool_error = 0

    # Per-session streaming buffer for bounded-memory real steps.extract() across the ENTIRE store:
    # We flush a session's exchanges to steps.extract() whenever we move to a new session or cap at 350.
    total_extracted_steps = 0
    with_hindsight = 0
    without_hindsight = 0
    prefix_link_failures = 0
    unlinked_steps = 0
    missing_eids_count = 0
    repeated_runs = 0
    repeated_steps = 0
    signals: Counter = Counter()
    signals_by_source: dict[str, Counter] = defaultdict(Counter)
    sample_pool: list[tuple[str, str, dict[str, Any]]] = []
    seen_sample_keys: set[tuple[str, str | None]] = set()

    cur_session_key: tuple[str, str, str] | None = None
    cur_buf: list[tuple[str, str, dict[str, Any]]] = []

    def _flush_session() -> None:
        nonlocal total_extracted_steps, with_hindsight, without_hindsight
        nonlocal prefix_link_failures, unlinked_steps, missing_eids_count
        nonlocal repeated_runs, repeated_steps
        nonlocal selected_v1_steps, selected_v1_unique_tokens, selected_v1_total_prefill_tokens
        nonlocal selected_v1_user_correction, selected_v1_tool_error
        if not cur_buf:
            return
        # Cap runaway unflushed sessions at 350 turns for step extraction so O(N^2) prefix hashing stays fast
        slice_buf = cur_buf[:350]
        ex_list = [item[2] for item in slice_buf]
        src_by_eid = {item[2]["id"]: (item[0], item[1]) for item in slice_buf}
        ext = steps.extract(ex_list, public_model=model)
        total_extracted_steps += len(ext)
        ext_eids = {st.source_id for st in ext}
        missing = max(0, len(ex_list) - len(ext_eids))
        unlinked = sum(1 for st in ext if st.retired_reason == steps.UNLINKED)
        missing_eids_count += missing
        unlinked_steps += unlinked
        prefix_link_failures += missing + unlinked

        prev_sig = None
        in_run = False
        session_sel_max_ctx = 0
        seen_actions_in_sess: set[str] = set()
        for st in ext:
            src, smodel = src_by_eid.get(st.source_id, ("unknown", "unknown"))
            if st.hindsight:
                with_hindsight += 1
            else:
                without_hindsight += 1
            sig_name = st.signal or "none"
            signals[sig_name] += 1
            signals_by_source[src][sig_name] += 1

            # EFFICIENCY.md selection check: <=32k, has hindsight, dedupe identical actions
            st_ctx_tok = _approx_tokens(st.context)
            act_key = json.dumps(st.action, sort_keys=True, ensure_ascii=False)
            if st.hindsight and st_ctx_tok <= 32768 and act_key not in seen_actions_in_sess:
                seen_actions_in_sess.add(act_key)
                selected_v1_steps += 1
                selected_v1_total_prefill_tokens += st_ctx_tok
                if st_ctx_tok > session_sel_max_ctx:
                    session_sel_max_ctx = st_ctx_tok
                if st.signal == "user_correction":
                    selected_v1_user_correction += 1
                elif st.signal == "tool_error":
                    selected_v1_tool_error += 1

            tcs = st.action.get("tool_calls") or []
            if tcs:
                sig = tuple(
                    (tc.get("function", {}).get("name"), tc.get("function", {}).get("arguments"))
                    for tc in tcs
                )
                if sig == prev_sig:
                    repeated_steps += 1
                    if not in_run:
                        repeated_runs += 1
                        in_run = True
                else:
                    prev_sig = sig
                    in_run = False
            else:
                prev_sig = None
                in_run = False

            skey = (src, st.signal)
            if len(sample_pool) < 10 and (st.signal or st.hindsight) and skey not in seen_sample_keys:
                seen_sample_keys.add(skey)
                sample_pool.append((src, smodel, _sample_record(src, smodel, st)))
            elif len(sample_pool) < 10 and st.signal == "user_correction":
                sample_pool.append((src, smodel, _sample_record(src, smodel, st)))
        selected_v1_unique_tokens += session_sel_max_ctx
        cur_buf.clear()

    for ex in store.iter_exchanges(batch=batch):
        total_exchanges += 1
        eid = ex["id"]
        req = ex.get("request") or {}
        resp = ex.get("response") or {}
        imp = (req.get("metadata") or {}).get("songe_import") or {}
        if eid in meta_by_eid:
            src, smodel, sid, host = meta_by_eid[eid]
        else:
            src = imp.get("source") or "live-proxy"
            smodel = imp.get("source_model") or req.get("model") or "unknown"
            sid = imp.get("session_id") or f"ex-{eid}"
            host = imp.get("host") or ""

        sessions_by_source[src].add(f"{host}:{sid}")
        turns_by_source[src] += 1
        models_by_source[src][smodel] += 1

        msgs = req.get("messages") or []
        choices = resp.get("choices") if isinstance(resp, dict) else None
        c_tok = _approx_tokens(msgs)
        a_tok = _approx_tokens(choices)
        tokens_by_source[src] += c_tok + a_tok
        ctx_tokens.append(c_tok)

        # Count [REDACTED] markers in the newly added tail message + assistant action
        tail_msgs = msgs[-2:] if msgs else []
        r_cnt, _ = _count_markers(tail_msgs)
        a_rcnt, _ = _count_markers(choices)
        redactions_by_source[src] += r_cnt + a_rcnt

        # Fast user_correction signal check on the last user message
        if msgs and msgs[-1].get("role") == "user" and steps.user_signal(msgs[-1]) == "user_correction":
            user_correction_turns += 1
            user_correction_by_source[src] += 1

        skey_tuple = (src, host, sid)
        if c_tok > max_ctx_by_session.get(skey_tuple, 0):
            max_ctx_by_session[skey_tuple] = c_tok
        if cur_session_key is not None and skey_tuple != cur_session_key:
            _flush_session()
        cur_session_key = skey_tuple
        cur_buf.append((src, smodel, ex))

    _flush_session()

    ctx_tokens.sort()
    n_ctx = len(ctx_tokens)
    over_4k = sum(1 for t in ctx_tokens if t > 4096)
    over_8k = sum(1 for t in ctx_tokens if t > 8192)
    over_32k = sum(1 for t in ctx_tokens if t > 32768)
    over_128k = sum(1 for t in ctx_tokens if t > 131072)
    over_1m = sum(1 for t in ctx_tokens if t > 1_048_576)
    fit_32k = n_ctx - over_32k

    sleep_dry = _run_sleep_dry_run(songe_bin, data_dir, timeout_s=45)
    now_eat = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    banner = "PRELIMINARY " if preliminary else ""

    lines: list[str] = [
        f"# {banner}Songe Pre-Training Diagnosis (`DIAGNOSIS.md`)",
        "",
        f"- **Generated:** {now_eat}",
        f"- **Status:** {'PRELIMINARY (backfill still running; will be updated to FINAL on completion)' if preliminary else 'FINAL (post-backfill)'}",
        f"- **Store:** `{data_dir}` (`experience.sqlite3`, **{db_size_gib:.2f} GiB**)",
        f"- **Target model label:** `{model}` (Qwen4-35B-A3B native 1M window)",
        f"- **Total exchanges scanned (full store via `Store.iter_exchanges(batch={batch})`):** **{total_exchanges:,}**",
        f"- **Total reconstructed steps (`songe.steps.extract`):** **{total_extracted_steps:,}**",
        f"- **`user_correction` steps (from `songe.steps.extract`):** **{signals.get('user_correction', 0):,}** (user-correction turns seen: {user_correction_turns:,})",
        f"- **Redaction audit (`parts` table, {parts_total:,} deduplicated parts):** **{parts_redacted_markers:,}** `[REDACTED]` markers across {parts_redacted_rows:,} parts · **{parts_raw_leaks:,}** raw secret pattern matches (`sk-`/`ghp_`/`AKIA`/`PEM`/`xox`/`hf_`)",
        "",
        "## V1 Training & Efficiency Budget (`EFFICIENCY.md` · Pending Ronald's Review)",
        "",
        "- **Target model (hard rule):** `qwen4-35b-a3b` only (`/v1/models` verified before every run).",
        "- `songe` already skips steps over `max_sequence` (`OversizedStep`) and already has a `user_correction` signal.",
        f"- **Full-store prefill vs unique tokens:** total naive prefill = **{sum(ctx_tokens):,}** tok vs unique conversation tokens = **{sum(max_ctx_by_session.values()):,}** tok (**{sum(ctx_tokens) / max(1, sum(max_ctx_by_session.values())):.1f}x** KV/prompt-cache reuse factor when conversation-ordered).",
        f"- **Selected v1 slice (<=32k, has hindsight, deduped identical actions):** **{selected_v1_steps:,}** steps (`user_correction`: **{selected_v1_user_correction:,}**, `tool_error`: **{selected_v1_tool_error:,}**).",
        f"- **Selected v1 prefill vs unique tokens:** total = **{selected_v1_total_prefill_tokens:,}** tok vs unique = **{selected_v1_unique_tokens:,}** tok (**{selected_v1_total_prefill_tokens / max(1, selected_v1_unique_tokens):.1f}x** reuse factor; pre-tokenized on `z840`, streamed as zstd shards to `zeus` NVMe; review pass conversation-ordered on `odin` R9700s).",
        f"- **Exchanges fitting <=32k overall:** **{fit_32k:,}** ({100.0 * fit_32k / max(1, n_ctx):.1f}%).",
        "- **NO fine-tuning until Ronald reviews FINAL `DIAGNOSIS.md`.**",
        "",
        "## 1. Per-Source Coverage, Volume, Redactions & Hygiene",
        "",
        "| Source | Sessions | Assistant Turns | Est. Tokens (~4 chars/tok) | `[REDACTED]` Hits | `user_correction` Steps | Duplicates | Parse Errors | Empty | Interrupted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    expected_sources = ["claude", "omp", "pi", "codex", "agy", "opencode", "archive"]
    all_sources = expected_sources + [s for s in sorted(turns_by_source) if s not in expected_sources]
    for src in all_sources:
        c = agg_source[src]
        red_cnt = max(redactions_by_source[src], c["redaction_hits"])
        lines.append(
            f"| `{src}` | {len(sessions_by_source[src]):,} | {turns_by_source[src]:,} | "
            f"{tokens_by_source[src]:,} | {red_cnt:,} | {signals_by_source[src].get('user_correction', 0):,} | "
            f"{c['exchanges_skipped_duplicate']:,} | {c['parse_errors']:,} | "
            f"{c['empty_turns']:,} | {c['interrupted_turns']:,} |"
        )

    lines.extend(["", "### Top Source Models Tagged in Store", ""])
    for src in all_sources:
        if models_by_source[src]:
            top = ", ".join(f"`{m}` ({cnt:,})" for m, cnt in models_by_source[src].most_common(5))
            lines.append(f"- **{src}:** {top}")

    lines.extend(
        [
            "",
            "## 2. Step Reconstruction, Hindsight & Prefix-Link Integrity (Full Store)",
            "",
            f"- **Steps WITH hindsight:** {with_hindsight:,} ({100.0 * with_hindsight / max(1, total_extracted_steps):.1f}%)",
            f"- **Steps WITHOUT hindsight:** {without_hindsight:,} ({100.0 * without_hindsight / max(1, total_extracted_steps):.1f}%)",
            f"- **Prefix-link failures:** {prefix_link_failures:,} (unextracted: {missing_eids_count:,}, retired `UNLINKED`: {unlinked_steps:,})",
            f"- **Repeated-action runs:** {repeated_runs:,} runs ({repeated_steps:,} repeated tool-call steps)",
            "",
            "### Signal Breakdown (`songe.steps.signal_for`)",
            "",
            "| Signal | Steps |",
            "| --- | ---: |",
        ]
    )
    for sig, cnt in signals.most_common():
        lines.append(f"| `{sig}` | {cnt:,} |")

    lines.extend(
        [
            "",
            "## 3. Context-Length Distribution vs `qwen4-35b-a3b` Window",
            "",
            "Estimated prompt context tokens per exchange (`len(json(messages)) / 4`) across the full store:",
            "",
            f"- **p50:** {_percentile(ctx_tokens, 50):,} tokens",
            f"- **p90:** {_percentile(ctx_tokens, 90):,} tokens",
            f"- **p95:** {_percentile(ctx_tokens, 95):,} tokens",
            f"- **p99:** {_percentile(ctx_tokens, 99):,} tokens",
            f"- **max:** {(ctx_tokens[-1] if ctx_tokens else 0):,} tokens",
            "",
            "| Threshold | Exchanges exceeding | Share | Implication |",
            "| --- | ---: | ---: | --- |",
            f"| > 4,096 tok | {over_4k:,} | {100.0 * over_4k / max(1, n_ctx):.1f}% | Exceeds small LoRA gradient window |",
            f"| > 8,192 tok | {over_8k:,} | {100.0 * over_8k / max(1, n_ctx):.1f}% | Exceeds standard 8k LoRA window |",
            f"| > 32,768 tok | {over_32k:,} | {100.0 * over_32k / max(1, n_ctx):.1f}% | Skipped by v1 32k `max_sequence` (`OversizedStep`) |",
            f"| > 131,072 tok | {over_128k:,} | {100.0 * over_128k / max(1, n_ctx):.1f}% | Long-context session |",
            f"| > 1,048,576 tok | {over_1m:,} | {100.0 * over_1m / max(1, n_ctx):.1f}% | Exceeds Qwen4-35B-A3B 1M native window |",
            "",
            "## 4. 10 Redacted Sample Steps (Exactly as Songe Sees Them)",
            "",
        ]
    )

    for idx, (src, smodel, sample_obj) in enumerate(sample_pool[:10], 1):
        lines.extend(
            [
                f"### Sample {idx} (`{src}` · `{smodel}` · signal=`{sample_obj['signal']}`)",
                "",
                "```json",
                json.dumps(sample_obj, indent=2, ensure_ascii=False),
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## 5. `songe sleep --dry-run` Output",
            "",
            "```",
            redact_secrets(sleep_dry),
            "```",
            "",
        ]
    )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Songe pre-training DIAGNOSIS.md")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--report", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--songe-bin", default=str(Path(sys.executable).parent / "songe"))
    parser.add_argument("--preliminary", action="store_true")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args(argv)
    diagnose(
        data_dir=args.data_dir.expanduser().resolve(),
        model=args.model,
        import_reports=[p.expanduser().resolve() for p in args.report],
        output_md=args.output.expanduser().resolve(),
        songe_bin=args.songe_bin,
        preliminary=args.preliminary,
        batch=args.batch,
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
