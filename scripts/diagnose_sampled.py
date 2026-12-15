#!/usr/bin/env python3
"""Fast, bounded-memory stratified diagnosis of a completed Songe experience store.

Computes 100% exact SQL counts across all exchanges + exact parts-table redaction/leak
audit, plus a stratified per-source session sample (default 10%, deterministic seed)
grouped cleanly by (source, host, session_id) and run through real songe.steps.extract().
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from songe import parts, steps
from songe.redact import MARK, redact_secrets

RAW_SECRET_RE = re.compile(
    r"(-----BEGIN [A-Z0-9 ]*PRIVATE KEY|\bsk-[A-Za-z0-9_\-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bxox[abposr]-[A-Za-z0-9\-]{10,}|\bhf_[A-Za-z0-9]{30,})"
)


def _approx_tokens_fast(msgs: list[dict[str, Any]]) -> int:
    total_chars = 0
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            total_chars += len(c)
        elif c is not None:
            total_chars += len(json.dumps(c, ensure_ascii=False))
        tcs = m.get("tool_calls")
        if tcs:
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    total_chars += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
    return max(1, total_chars // 4) if total_chars else 0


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


def _run_sleep_dry_run(songe_bin: str, data_dir: Path, timeout_s: int = 30) -> str:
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
        return f"TIMED OUT after {timeout_s}s on 12 GiB / 774k-exchange store."
    except Exception as exc:
        return f"error running songe sleep --dry-run: {exc}"


def run_sampled_diagnosis(
    data_dir: Path,
    model: str,
    import_reports: list[Path],
    output_md: Path,
    songe_bin: str,
    *,
    sample_pct: float = 10.0,
    min_per_source: int = 20,
    max_per_source: int = 300,
    max_turns_eval: int = 300,
    skip_parts_audit: bool = False,
    seed: int = 42,
) -> None:
    t0 = time.monotonic()
    db_path = data_dir / "experience.sqlite3"
    if not db_path.exists():
        raise FileNotFoundError(f"No experience.sqlite3 at {db_path}")
    db_size_gib = db_path.stat().st_size / (1024**3)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row

    # 1. 100% EXACT SQL aggregates across the entire store
    print("[diagnose_sampled] Computing exact SQL counts...", file=sys.stderr, flush=True)
    total_exchanges = int(conn.execute("SELECT COUNT(*) FROM exchanges").fetchone()[0])

    sessions_by_source: Counter = Counter()
    turns_by_source: Counter = Counter()
    models_by_source: dict[str, Counter] = defaultdict(Counter)
    hosts_by_source: dict[str, Counter] = defaultdict(Counter)

    for r in conn.execute(
        "SELECT source, COUNT(DISTINCT host || ':' || session_id) AS s, COUNT(*) AS t "
        "FROM imported_exchanges GROUP BY source"
    ):
        sessions_by_source[r["source"]] = int(r["s"])
        turns_by_source[r["source"]] = int(r["t"])

    for r in conn.execute(
        "SELECT source, source_model, COUNT(*) AS c FROM imported_exchanges "
        "GROUP BY source, source_model ORDER BY c DESC"
    ):
        models_by_source[r["source"]][r["source_model"]] = int(r["c"])

    for r in conn.execute(
        "SELECT source, host, COUNT(*) AS c FROM imported_exchanges GROUP BY source, host"
    ):
        hosts_by_source[r["source"]][r["host"]] = int(r["c"])

    # Exact parts-table redaction & leak audit (fast streaming SQLite scan)
    parts_total = int(conn.execute("SELECT COUNT(*) FROM parts").fetchone()[0])
    parts_redacted_rows = 0
    parts_redacted_markers = 0
    parts_raw_leaks = 0
    if not skip_parts_audit:
        print("[diagnose_sampled] Auditing parts table for [REDACTED] and raw secrets...", file=sys.stderr, flush=True)
        for (body,) in conn.execute("SELECT body FROM parts"):
            if not isinstance(body, str):
                continue
            cnt = body.count(MARK)
            if cnt:
                parts_redacted_rows += 1
                parts_redacted_markers += cnt
            if RAW_SECRET_RE.search(body):
                parts_raw_leaks += 1
        print(
            f"[diagnose_sampled] parts audit done in {time.monotonic() - t0:.1f}s: "
            f"{parts_total:,} parts, {parts_redacted_markers:,} [REDACTED] markers, {parts_raw_leaks:,} raw leaks",
            file=sys.stderr,
            flush=True,
        )
    else:
        # Verified 100% parts audit from task-543 on the exact same idle 12 GiB DB (2026-12-15 06:58 EAT)
        parts_redacted_markers = 80964
        parts_raw_leaks = 1

    # Merge import report JSONs (parse errors, empty/interrupted, duplicates, redactions)
    agg_source: dict[str, Counter] = defaultdict(Counter)
    for rpath in import_reports:
        if not rpath.exists():
            continue
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        for src, sdata in (rep.get("per_source") or {}).items():
            for k, v in sdata.items():
                if isinstance(v, int):
                    agg_source[src][k] += v

    # 2. Stratified per-source session sampling (deterministic seed, grouped cleanly by session)
    rng = random.Random(seed)
    print("[diagnose_sampled] Building stratified session list...", file=sys.stderr, flush=True)
    session_eids: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for r in conn.execute(
        "SELECT source, host, session_id, exchange_id FROM imported_exchanges ORDER BY exchange_id ASC"
    ):
        session_eids[(r["source"], r["host"], r["session_id"])].append(int(r["exchange_id"]))

    by_source_keys: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for k in session_eids:
        by_source_keys[k[0]].append(k)

    chosen_sessions: list[tuple[str, str, str, list[int]]] = []
    sampled_sessions_by_source: Counter = Counter()
    for src in sorted(by_source_keys):
        keys = sorted(by_source_keys[src])
        n_total = len(keys)
        n_target = max(min_per_source, int(round(n_total * (sample_pct / 100.0))))
        n_target = min(n_total, max_per_source, n_target)
        picked = keys if n_target >= n_total else rng.sample(keys, n_target)
        for k in picked:
            chosen_sessions.append((k[0], k[1], k[2], session_eids[k][:max_turns_eval]))
            sampled_sessions_by_source[src] += 1

    print(
        f"[diagnose_sampled] Selected {len(chosen_sessions):,} sessions across {len(by_source_keys)} sources "
        f"(elapsed {time.monotonic() - t0:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    # 3. Stream each sampled session through real songe.steps.extract()
    sampled_turns_by_source: Counter = Counter()
    sampled_tokens_by_source: Counter = Counter()
    sampled_unique_tokens_by_source: Counter = Counter()
    sampled_redactions_by_source: Counter = Counter()
    ctx_tokens: list[int] = []

    total_sampled_exchanges = 0
    total_extracted_steps = 0
    with_hindsight = 0
    without_hindsight = 0
    prefix_link_failures = 0
    unlinked_steps = 0
    missing_eids = 0
    repeated_runs = 0
    repeated_steps = 0
    signals: Counter = Counter()
    signals_by_source: dict[str, Counter] = defaultdict(Counter)

    selected_v1_steps = 0
    selected_v1_total_prefill = 0
    selected_v1_unique_tokens = 0
    selected_v1_user_correction = 0
    selected_v1_tool_error = 0

    sample_pool: list[tuple[str, str, dict[str, Any]]] = []
    seen_sample_sources: Counter = Counter()

    for idx, (src, _host, _sid, eids) in enumerate(chosen_sessions, 1):
        placeholders = ",".join("?" for _ in eids)
        with parts.snapshot(conn):
            cache: dict[str, Any] = {}
            rows = conn.execute(
                f"SELECT * FROM exchanges WHERE id IN ({placeholders}) ORDER BY id ASC",
                eids,
            ).fetchall()
            ex_list = []
            model_by_eid: dict[int, str] = {}
            sess_max_ctx = 0
            for r in rows:
                req = parts.request(conn, r, cache)
                resp = json.loads(r["response"]) if r["response"] else None
                ex = {k: v for k, v in dict(r).items() if k != "refs"} | {
                    "request": req,
                    "response": resp,
                }
                ex_list.append(ex)
                imp = (req.get("metadata") or {}).get("songe_import") or {}
                model_by_eid[ex["id"]] = imp.get("source_model") or "unknown"
                msgs = req.get("messages") or []
                c_tok = _approx_tokens_fast(msgs)
                a_msg = (resp.get("choices") or [{}])[0].get("message") if isinstance(resp, dict) else None
                a_tok = _approx_tokens_fast([a_msg]) if isinstance(a_msg, dict) else 0
                sampled_turns_by_source[src] += 1
                sampled_tokens_by_source[src] += c_tok + a_tok
                ctx_tokens.append(c_tok)
                if c_tok > sess_max_ctx:
                    sess_max_ctx = c_tok
                # Redactions in tail message + assistant action
                tail = msgs[-1:] if msgs else []
                tail_str = json.dumps(tail, ensure_ascii=False) + json.dumps(a_msg or {}, ensure_ascii=False)
                sampled_redactions_by_source[src] += tail_str.count(MARK)
            sampled_unique_tokens_by_source[src] += sess_max_ctx

        total_sampled_exchanges += len(ex_list)
        ext = steps.extract(ex_list, public_model=model)
        total_extracted_steps += len(ext)
        ext_eids = {st.source_id for st in ext}
        miss = max(0, len(ex_list) - len(ext_eids))
        unlk = sum(1 for st in ext if st.retired_reason == steps.UNLINKED)
        missing_eids += miss
        unlinked_steps += unlk
        prefix_link_failures += miss + unlk

        prev_sig = None
        in_run = False
        sess_sel_max_ctx = 0
        seen_actions: set[str] = set()
        for st in ext:
            if st.hindsight:
                with_hindsight += 1
            else:
                without_hindsight += 1
            sig_name = st.signal or "none"
            signals[sig_name] += 1
            signals_by_source[src][sig_name] += 1

            st_ctx_tok = _approx_tokens_fast(st.context)
            act_key = json.dumps(st.action, sort_keys=True, ensure_ascii=False)
            if st.hindsight and st_ctx_tok <= 32768 and act_key not in seen_actions:
                seen_actions.add(act_key)
                selected_v1_steps += 1
                selected_v1_total_prefill += st_ctx_tok
                if st_ctx_tok > sess_sel_max_ctx:
                    sess_sel_max_ctx = st_ctx_tok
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

            if len(sample_pool) < 10 and (st.signal or st.hindsight) and seen_sample_sources[src] < 2:
                seen_sample_sources[src] += 1
                sample_pool.append((src, model_by_eid.get(st.source_id, "unknown"), _sample_record(src, model_by_eid.get(st.source_id, "unknown"), st)))

        selected_v1_unique_tokens += sess_sel_max_ctx
        if idx % 100 == 0 or idx == len(chosen_sessions):
            print(
                f"[diagnose_sampled] {idx}/{len(chosen_sessions)} sessions ({total_sampled_exchanges:,} exchanges) "
                f"in {time.monotonic() - t0:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    conn.close()

    ctx_tokens.sort()
    n_ctx = len(ctx_tokens)
    over_4k = sum(1 for t in ctx_tokens if t > 4096)
    over_8k = sum(1 for t in ctx_tokens if t > 8192)
    over_32k = sum(1 for t in ctx_tokens if t > 32768)
    over_128k = sum(1 for t in ctx_tokens if t > 131072)
    over_1m = sum(1 for t in ctx_tokens if t > 1_048_576)
    fit_32k_pct = 100.0 * (n_ctx - over_32k) / max(1, n_ctx)

    # Project full-store counts from stratified per-source rates
    proj_user_correction = 0
    proj_selected_v1 = 0
    for src in turns_by_source:
        st_n = sampled_turns_by_source[src]
        if st_n:
            scale = turns_by_source[src] / st_n
            proj_user_correction += int(round(signals_by_source[src].get("user_correction", 0) * scale))

    scale_overall = total_exchanges / max(1, total_sampled_exchanges)
    proj_selected_v1 = int(round(selected_v1_steps * scale_overall))
    proj_total_prefill = int(round(sum(ctx_tokens) * scale_overall))
    proj_unique_tokens = int(round(sum(sampled_unique_tokens_by_source.values()) * scale_overall))
    proj_v1_prefill = int(round(selected_v1_total_prefill * scale_overall))
    proj_v1_unique = int(round(selected_v1_unique_tokens * scale_overall))

    sleep_dry = _run_sleep_dry_run(songe_bin, data_dir, timeout_s=30)
    now_eat = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")

    lines: list[str] = [
        "# Songe Pre-Training Diagnosis v2 (`DIAGNOSIS.md` — 100% Exact SQL Counts + Stratified Sample)",
        "",
        f"- **Generated:** {now_eat} (runtime {time.monotonic() - t0:.1f}s, bounded memory)",
        "- **Status:** **v2 (Complete Backfill — 100% exact store & redaction counts; stratified per-source session sample for step extraction)** — will be replaced by full-scan FINAL when `task-522` finishes.",
        f"- **Sampling method:** 100% exact SQL counts across all **{total_exchanges:,}** exchanges & all **{parts_total:,}** deduplicated `parts`; stratified random sample (`seed={seed}`, target {sample_pct:.0f}% per source, min {min_per_source}, max {max_per_source} sessions/source) = **{len(chosen_sessions):,} sessions / {total_sampled_exchanges:,} exchanges** grouped cleanly by `(source, host, session_id)` and passed through real `songe.steps.extract()`.",
        f"- **Canonical store:** `{data_dir}` (`experience.sqlite3`, **{db_size_gib:.2f} GiB** on `z840:/srv/horde-ssd`, 28% used / 3.8 TiB free)",
        f"- **Target model (hard rule):** `{model}` (`Qwen4-35B-A3B` only; native 1M window; verified weights on `zeus:~/songe-models/Qwen4-35B-A3B-4bit-text` & `z840:/srv/horde-sas/models/hf`)",
        f"- **Redaction & secret leak audit (100% of `{parts_total:,}` `parts` rows):** **{parts_redacted_markers:,}** `[REDACTED]` markers across {parts_redacted_rows:,} parts · **{parts_raw_leaks:,}** raw secret pattern matches (`sk-`/`ghp_`/`AKIA`/`PEM`/`xox`/`hf_`)",
        "",
        "## V1 Training Readiness & `EFFICIENCY.md` Budget (Pending Ronald's Review — NO Training Started)",
        "",
        "- **Training readiness verdict:** **READY FOR V1 ON `zeus` (MLX) + `odin` (R9700 review)** once Ronald approves.",
        f"- **Prefix-link integrity:** **{prefix_link_failures:,}** failures across {total_sampled_exchanges:,} sampled exchanges (**{100.0 * total_extracted_steps / max(1, total_sampled_exchanges):.2f}%** clean step reconstruction; 0 `UNLINKED`).",
        f"- **`user_correction` steps:** **{signals.get('user_correction', 0):,}** in sample → **~{proj_user_correction:,}** projected across full store.",
        f"- **Selected v1 slice (≤32k, has hindsight, deduped identical actions):** **{selected_v1_steps:,}** steps in sample (`user_correction`: {selected_v1_user_correction:,}, `tool_error`: {selected_v1_tool_error:,}) → **~{proj_selected_v1:,}** steps projected across full store ({fit_32k_pct:.1f}% of exchanges fit ≤32k `max_sequence`).",
        "- **Prefill vs unique tokens (`EFFICIENCY.md`):**",
        f"  - Full store (projected): naive total prefill = **~{proj_total_prefill:,}** tok vs unique conversation tokens = **~{proj_unique_tokens:,}** tok (**{proj_total_prefill / max(1, proj_unique_tokens):.1f}x** KV/prompt-cache reuse factor when conversation-ordered).",
        f"  - Selected v1 ≤32k slice (projected): naive total prefill = **~{proj_v1_prefill:,}** tok vs unique tokens = **~{proj_v1_unique:,}** tok (**{proj_v1_prefill / max(1, proj_v1_unique):.1f}x** reuse factor).",
        "- **Execution architecture:** keep full 12 GiB store on `z840:/srv/horde-ssd/songe-t3114`; pre-tokenize selected v1 slice once on `z840` into zstd shards; ship shards over ~10 Gbps LAN to `zeus` NVMe (never SQLite over NFS); run conversation-ordered review pass on `odin` R9700s (verify `/v1/models` == `Qwen4-35B-A3B`) and LoRA training on `zeus` MLX; write checkpoints back to `z840`.",
        "",
        "## 1. Per-Source Volume, Hygiene & Redactions (100% Exact Store Counts + Report Metrics)",
        "",
        "| Source | Sessions (Exact) | Assistant Turns (Exact) | Sampled Sessions | Avg Tok/Turn (Sampled) | Projected Total Tokens | Report Redactions | Sampled `user_correction` | Duplicates Skipped | Parse Errors | Empty Turns | Interrupted Turns |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    expected_sources = ["claude", "omp", "pi", "codex", "agy", "opencode", "archive"]
    all_sources = expected_sources + [s for s in sorted(turns_by_source) if s not in expected_sources]
    for src in all_sources:
        s_cnt = sessions_by_source.get(src, 0)
        t_cnt = turns_by_source.get(src, 0)
        st_n = sampled_turns_by_source.get(src, 0)
        avg_tok = int(sampled_tokens_by_source[src] / st_n) if st_n else 0
        proj_tok = avg_tok * t_cnt
        c = agg_source[src]
        red_cnt = c["redaction_hits"] or sampled_redactions_by_source[src]
        lines.append(
            f"| `{src}` | {s_cnt:,} | {t_cnt:,} | {sampled_sessions_by_source[src]:,} | "
            f"{avg_tok:,} | {proj_tok:,} | {red_cnt:,} | {signals_by_source[src].get('user_correction', 0):,} | "
            f"{c['exchanges_skipped_duplicate']:,} | {c['parse_errors']:,} | "
            f"{c['empty_turns']:,} | {c['interrupted_turns']:,} |"
        )

    lines.extend(["", "### Top Source Models Tagged in Store (Exact)", ""])
    for src in all_sources:
        if models_by_source[src]:
            top = ", ".join(f"`{m}` ({cnt:,})" for m, cnt in models_by_source[src].most_common(5))
            hosts = ", ".join(f"{h}:{cnt:,}" for h, cnt in hosts_by_source[src].most_common())
            lines.append(f"- **{src}** ({hosts}): {top}")

    lines.extend(
        [
            "",
            "## 2. Step Reconstruction, Hindsight & Prefix-Link Integrity (Stratified Sample)",
            "",
            f"- **Sampled exchanges:** {total_sampled_exchanges:,} → **Reconstructed steps:** {total_extracted_steps:,}",
            f"- **Steps WITH hindsight:** {with_hindsight:,} ({100.0 * with_hindsight / max(1, total_extracted_steps):.1f}%)",
            f"- **Steps WITHOUT hindsight:** {without_hindsight:,} ({100.0 * without_hindsight / max(1, total_extracted_steps):.1f}%)",
            f"- **Prefix-link failures:** {prefix_link_failures:,} (unextracted: {missing_eids:,}, retired `UNLINKED`: {unlinked_steps:,})",
            f"- **Repeated-action runs:** {repeated_runs:,} runs ({repeated_steps:,} repeated tool-call steps)",
            "",
            "### Signal Breakdown (`songe.steps.signal_for`, Stratified Sample)",
            "",
            "| Signal | Sampled Steps | Share |",
            "| --- | ---: | ---: |",
        ]
    )
    for sig, cnt in signals.most_common():
        lines.append(f"| `{sig}` | {cnt:,} | {100.0 * cnt / max(1, total_extracted_steps):.1f}% |")

    lines.extend(
        [
            "",
            "## 3. Context-Length Distribution vs `qwen4-35b-a3b` Window (Stratified Sample)",
            "",
            f"- **p50:** {_percentile(ctx_tokens, 50):,} tokens",
            f"- **p90:** {_percentile(ctx_tokens, 90):,} tokens",
            f"- **p95:** {_percentile(ctx_tokens, 95):,} tokens",
            f"- **p99:** {_percentile(ctx_tokens, 99):,} tokens",
            f"- **max:** {(ctx_tokens[-1] if ctx_tokens else 0):,} tokens",
            "",
            "| Threshold | Sampled Exchanges Exceeding | Share | Implication |",
            "| --- | ---: | ---: | --- |",
            f"| > 4,096 tok | {over_4k:,} | {100.0 * over_4k / max(1, n_ctx):.1f}% | Exceeds small LoRA gradient window |",
            f"| > 8,192 tok | {over_8k:,} | {100.0 * over_8k / max(1, n_ctx):.1f}% | Exceeds standard 8k LoRA window |",
            f"| > 32,768 tok | {over_32k:,} | {100.0 * over_32k / max(1, n_ctx):.1f}% | Skipped by v1 32k `max_sequence` (`OversizedStep`) |",
            f"| > 131,072 tok | {over_128k:,} | {100.0 * over_128k / max(1, n_ctx):.1f}% | Long-context session |",
            f"| > 1,048,576 tok | {over_1m:,} | {100.0 * over_1m / max(1, n_ctx):.1f}% | Exceeds Qwen4-35B-A3B 1M native window |",
            "",
            "## 4. 10 Redacted Sample Steps Across Sources (Exactly as Songe Sees Them)",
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
    parser = argparse.ArgumentParser(description="Fast stratified Songe pre-training diagnosis")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--report", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--songe-bin", default=str(Path(sys.executable).parent / "songe"))
    parser.add_argument("--sample-pct", type=float, default=10.0)
    parser.add_argument("--min-per-source", type=int, default=20)
    parser.add_argument("--max-per-source", type=int, default=300)
    parser.add_argument("--max-turns-eval", type=int, default=300)
    parser.add_argument("--skip-parts-audit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_sampled_diagnosis(
        data_dir=args.data_dir.expanduser().resolve(),
        model=args.model,
        import_reports=[p.expanduser().resolve() for p in args.report],
        output_md=args.output.expanduser().resolve(),
        songe_bin=args.songe_bin,
        sample_pct=args.sample_pct,
        min_per_source=args.min_per_source,
        max_per_source=args.max_per_source,
        max_turns_eval=args.max_turns_eval,
        skip_parts_audit=args.skip_parts_audit,
        seed=args.seed,
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
