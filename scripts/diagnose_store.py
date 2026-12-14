#!/usr/bin/env python3
"""Generate DIAGNOSIS.md inspecting a Songe experience store before any fine-tuning."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from songe import steps
from songe.log import Store
from songe.redact import redact_secrets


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


def _run_sleep_dry_run(songe_bin: str, data_dir: Path) -> str:
    try:
        proc = subprocess.run(
            [songe_bin, "--data-dir", str(data_dir), "sleep", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode == 0 and out:
            return out
        return f"exit={proc.returncode}\nstdout:\n{out}\nstderr:\n{err}".strip()
    except Exception as exc:
        return f"error running songe sleep --dry-run: {exc}"


def diagnose(
    data_dir: Path,
    model: str,
    import_reports: list[Path],
    output_md: Path,
    songe_bin: str,
) -> None:
    store = Store(data_dir)
    exchanges = store.exchanges()

    # Load import metadata per exchange_id if table exists
    meta_by_eid: dict[int, dict[str, Any]] = {}
    db_path = data_dir / "experience.sqlite3"
    if db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "imported_exchanges" in tables:
                for r in conn.execute(
                    "SELECT exchange_id, source, source_model, session_id, host FROM imported_exchanges"
                ):
                    meta_by_eid[int(r["exchange_id"])] = dict(r)
        finally:
            conn.close()

    # Aggregate import reports (Terminus + Z840 etc.)
    agg_source: dict[str, Counter] = defaultdict(Counter)
    for rpath in import_reports:
        if not rpath.exists():
            continue
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        for src, sdata in (rep.get("per_source") or {}).items():
            for k, v in sdata.items():
                if isinstance(v, int):
                    agg_source[src][k] += v

    # Per-source exchange & token stats from actual stored exchanges
    sessions_by_source: dict[str, set[str]] = defaultdict(set)
    turns_by_source: Counter = Counter()
    tokens_by_source: Counter = Counter()
    models_by_source: dict[str, Counter] = defaultdict(Counter)
    ctx_tokens: list[int] = []
    ctx_tokens_by_source: dict[str, list[int]] = defaultdict(list)

    for ex in exchanges:
        eid = ex["id"]
        req = ex.get("request") or {}
        resp = ex.get("response") or {}
        imp = (req.get("metadata") or {}).get("songe_import") or meta_by_eid.get(eid) or {}
        src = imp.get("source") or "live-proxy"
        smodel = imp.get("source_model") or req.get("model") or "unknown"
        sid = imp.get("session_id") or f"ex-{eid}"
        sessions_by_source[src].add(f"{imp.get('host', '')}:{sid}")
        turns_by_source[src] += 1
        models_by_source[src][smodel] += 1

        msgs = req.get("messages") or []
        c_tok = _approx_tokens(msgs)
        a_tok = _approx_tokens(resp.get("choices"))
        tokens_by_source[src] += c_tok + a_tok
        ctx_tokens.append(c_tok)
        ctx_tokens_by_source[src].append(c_tok)

    # Run Songe's real step reconstruction!
    extracted = steps.extract(exchanges, public_model=model)
    extracted_eids = {st.source_id for st in extracted}
    unlinked_steps = [st for st in extracted if st.retired_reason == steps.UNLINKED]
    missing_eids = [ex["id"] for ex in exchanges if ex["id"] not in extracted_eids]
    prefix_link_failures = len(missing_eids) + len(unlinked_steps)

    with_hindsight = [st for st in extracted if st.hindsight]
    without_hindsight = [st for st in extracted if not st.hindsight]

    signals = Counter(st.signal or "none" for st in extracted)

    # Repeated-action runs (consecutive identical tool-call name+args within same conversation)
    steps_by_conv: dict[str, list[steps.Step]] = defaultdict(list)
    for st in extracted:
        steps_by_conv[st.conversation].append(st)

    repeated_runs = 0
    repeated_steps = 0
    for conv_steps in steps_by_conv.values():
        prev_sig = None
        in_run = False
        for st in conv_steps:
            tcs = st.action.get("tool_calls") or []
            if not tcs:
                prev_sig = None
                in_run = False
                continue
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

    ctx_tokens.sort()
    n_ctx = len(ctx_tokens)
    over_4k = sum(1 for t in ctx_tokens if t > 4096)
    over_8k = sum(1 for t in ctx_tokens if t > 8192)
    over_32k = sum(1 for t in ctx_tokens if t > 32768)
    over_128k = sum(1 for t in ctx_tokens if t > 131072)
    over_1m = sum(1 for t in ctx_tokens if t > 1_048_576)

    # Pick 10 diverse redacted sample steps (preferring steps with hindsight / signals across sources)
    samples: list[steps.Step] = []
    seen_sources: set[str] = set()
    prioritized = sorted(
        extracted,
        key=lambda s: (0 if s.signal else 1, 0 if s.hindsight else 1, s.source_id),
    )
    for st in prioritized:
        src = meta_by_eid.get(st.source_id, {}).get("source", "unknown")
        if src not in seen_sources or len(samples) < 10:
            if src not in seen_sources:
                seen_sources.add(src)
                samples.append(st)
        if len(samples) >= 10:
            break
    if len(samples) < 10:
        for st in prioritized:
            if st not in samples:
                samples.append(st)
            if len(samples) >= 10:
                break

    sleep_dry = _run_sleep_dry_run(songe_bin, data_dir)

    now_eat = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    lines: list[str] = [
        "# Songe Pre-Training Diagnosis (`DIAGNOSIS.md`)",
        "",
        f"- **Generated:** {now_eat}",
        f"- **Store:** `{data_dir}` (`experience.sqlite3`)",
        f"- **Target model label:** `{model}` (Qwen4-35B-A3B native context 1M tokens; practical MLX LoRA window 4k–32k on zeus 192 GB)",
        f"- **Total exchanges stored:** {len(exchanges):,}",
        f"- **Total reconstructed steps (`songe.steps.extract`):** {len(extracted):,}",
        "",
        "## 1. Per-Source Volume, Parse Errors, Redactions, Duplicates & Hygiene",
        "",
        "| Source | Sessions | Assistant turns | Est. tokens (~4 chars/tok) | Duplicates skipped | Redaction hits | Parse errors | Oversized skipped | Empty turns | Interrupted turns |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    all_sources = sorted(set(turns_by_source) | set(agg_source))
    for src in all_sources:
        c = agg_source[src]
        lines.append(
            f"| `{src}` | {len(sessions_by_source[src]):,} | {turns_by_source[src]:,} | "
            f"{tokens_by_source[src]:,} | {c['exchanges_skipped_duplicate']:,} | "
            f"{c['redaction_hits']:,} | {c['parse_errors']:,} | {c['oversized_skipped']:,} | "
            f"{c['empty_turns']:,} | {c['interrupted_turns']:,} |"
        )

    lines.extend(
        [
            "",
            "### Top Source Models Tagged",
            "",
        ]
    )
    for src in all_sources:
        top = ", ".join(f"`{m}` ({cnt:,})" for m, cnt in models_by_source[src].most_common(5))
        if top:
            lines.append(f"- **{src}:** {top}")

    lines.extend(
        [
            "",
            "## 2. Step Reconstruction, Hindsight & Prefix-Link Integrity",
            "",
            f"- **Steps WITH hindsight:** {len(with_hindsight):,} ({(100.0 * len(with_hindsight) / max(1, len(extracted))):.1f}%)",
            f"- **Steps WITHOUT hindsight:** {len(without_hindsight):,} ({(100.0 * len(without_hindsight) / max(1, len(extracted))):.1f}%)",
            f"- **Prefix-link failures:** {prefix_link_failures:,} (unextracted exchanges: {len(missing_eids):,}, retired `UNLINKED`: {len(unlinked_steps):,})",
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
            "Estimated prompt context tokens per exchange (`len(json(messages)) / 4`):",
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
            f"| > 32,768 tok | {over_32k:,} | {100.0 * over_32k / max(1, n_ctx):.1f}% | Exceeds practical single-step MLX training slice |",
            f"| > 131,072 tok | {over_128k:,} | {100.0 * over_128k / max(1, n_ctx):.1f}% | Long-context session |",
            f"| > 1,048,576 tok | {over_1m:,} | {100.0 * over_1m / max(1, n_ctx):.1f}% | Exceeds Qwen4-35B-A3B 1M native window |",
            "",
            "## 4. 10 Redacted Sample Steps (Exactly as Songe Sees Them)",
            "",
        ]
    )

    for idx, st in enumerate(samples, 1):
        meta = meta_by_eid.get(st.source_id, {})
        last_ctx = st.context[-1] if st.context else {}
        tool_names = [t.get("function", {}).get("name", "") for t in (st.tools or [])]
        hindsight_preview = [
            {"role": m.get("role"), "content": _truncate(str(m.get("content", "")), 180)}
            for m in (st.hindsight or [])[:2]
        ]
        sample_obj = {
            "source": meta.get("source", "unknown"),
            "source_model": meta.get("source_model", "unknown"),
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
        lines.extend(
            [
                f"### Sample {idx} (`{sample_obj['source']}` · `{sample_obj['source_model']}` · signal=`{sample_obj['signal']}`)",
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
    args = parser.parse_args(argv)
    diagnose(
        data_dir=args.data_dir.expanduser().resolve(),
        model=args.model,
        import_reports=[p.expanduser().resolve() for p in args.report],
        output_md=args.output.expanduser().resolve(),
        songe_bin=args.songe_bin,
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
