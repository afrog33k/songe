#!/usr/bin/env python3
"""Generate DIAGNOSIS.md inspecting a Songe experience store in bounded memory (<200 MB)."""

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

from songe import parts, steps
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
        return (
            f"TIMED OUT after {timeout_s}s — `songe sleep --dry-run` loads all exchanges "
            "into RAM via Store.exchanges() (observed >24 GiB RSS on 161k exchanges)."
        )
    except Exception as exc:
        return f"error running songe sleep --dry-run: {exc}"


def _load_exchange_row(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    req = parts.unpack(conn, row["request"], row["refs"])
    resp = json.loads(row["response"]) if row["response"] else None
    return {
        "id": row["id"],
        "created": row["created"],
        "path": row["path"],
        "request": req,
        "response": resp,
        "status": row["status"],
        "complete": bool(row["complete"]),
        "binding": row["binding"],
    }


def diagnose(
    data_dir: Path,
    model: str,
    import_reports: list[Path],
    output_md: Path,
    songe_bin: str,
    *,
    preliminary: bool = False,
    max_sessions_to_extract: int = 400,
) -> None:
    db_path = data_dir / "experience.sqlite3"
    if not db_path.exists():
        raise FileNotFoundError(f"No experience.sqlite3 at {db_path}")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row

    # 1. Fast exact SQL aggregates across the entire store
    total_exchanges = int(conn.execute("SELECT COUNT(*) FROM exchanges").fetchone()[0])
    db_size_gib = db_path.stat().st_size / (1024**3)

    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    has_imp = "imported_exchanges" in tables

    sessions_by_source: Counter = Counter()
    turns_by_source: Counter = Counter()
    models_by_source: dict[str, Counter] = defaultdict(Counter)
    unflushed_exchanges = 0

    if has_imp:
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
        imp_total = sum(turns_by_source.values())
        unflushed_exchanges = max(0, total_exchanges - imp_total)

    # Aggregate import report JSONs if provided
    agg_source: dict[str, Counter] = defaultdict(Counter)
    for rpath in import_reports:
        if not rpath.exists():
            continue
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        for src, sdata in (rep.get("per_source") or {}).items():
            for k, v in sdata.items():
                if isinstance(v, int):
                    agg_source[src][k] += v

    # 2. Stream a balanced sample of sessions across every present source through REAL songe.steps.extract()
    #    (keeps RAM < 150 MB and runtime < 15 seconds while exercising real prefix-linking & hindsight).
    sampled_sessions: list[tuple[str, str, str, list[int]]] = []
    if has_imp:
        present_sources = sorted(turns_by_source.keys())
        per_src_quota = max(1, max_sessions_to_extract // max(1, len(present_sources)))
        for src in present_sources:
            srows = conn.execute(
                """
                SELECT host, session_id, COUNT(*) AS n
                FROM imported_exchanges
                WHERE source = ?
                GROUP BY host, session_id
                HAVING n <= 350
                ORDER BY RANDOM()
                LIMIT ?
                """,
                (src, per_src_quota),
            ).fetchall()
            for sr in srows:
                eids = [
                    int(er[0])
                    for er in conn.execute(
                        "SELECT exchange_id FROM imported_exchanges "
                        "WHERE source = ? AND host = ? AND session_id = ? ORDER BY exchange_id ASC",
                        (src, sr["host"], sr["session_id"]),
                    )
                ]
                sampled_sessions.append((src, sr["host"], sr["session_id"], eids))

    tokens_by_source: Counter = Counter()
    sampled_turns_by_source: Counter = Counter()
    ctx_tokens: list[int] = []
    total_sampled_exchanges = 0
    total_extracted_steps = 0
    with_hindsight = 0
    without_hindsight = 0
    prefix_link_failures = 0
    unlinked_steps = 0
    missing_eids_count = 0
    repeated_runs = 0
    repeated_steps = 0
    signals: Counter = Counter()
    sample_pool: list[tuple[str, str, steps.Step]] = []

    for src, _host, _sid, eids in sampled_sessions:
        if not eids:
            continue
        placeholders = ",".join("?" for _ in eids)
        rows = conn.execute(
            f"SELECT id,created,path,request,response,status,complete,binding,refs "
            f"FROM exchanges WHERE id IN ({placeholders}) ORDER BY id ASC",
            eids,
        ).fetchall()
        session_exchanges = []
        model_by_eid: dict[int, str] = {}
        for r in rows:
            ex = _load_exchange_row(conn, r)
            session_exchanges.append(ex)
            req = ex["request"] or {}
            imp_meta = (req.get("metadata") or {}).get("songe_import") or {}
            model_by_eid[ex["id"]] = imp_meta.get("source_model") or "unknown"
            c_tok = _approx_tokens(req.get("messages") or [])
            a_tok = _approx_tokens((ex["response"] or {}).get("choices"))
            tokens_by_source[src] += c_tok + a_tok
            sampled_turns_by_source[src] += 1
            ctx_tokens.append(c_tok)

        total_sampled_exchanges += len(session_exchanges)
        ext = steps.extract(session_exchanges, public_model=model)
        total_extracted_steps += len(ext)
        ext_eids = {st.source_id for st in ext}
        missing = len(session_exchanges) - len(ext_eids)
        unlinked = sum(1 for st in ext if st.retired_reason == steps.UNLINKED)
        missing_eids_count += max(0, missing)
        unlinked_steps += unlinked
        prefix_link_failures += max(0, missing) + unlinked

        prev_sig = None
        in_run = False
        for st in ext:
            if st.hindsight:
                with_hindsight += 1
            else:
                without_hindsight += 1
            signals[st.signal or "none"] += 1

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

            if len(sample_pool) < 60 and (st.signal or st.hindsight):
                sample_pool.append((src, model_by_eid.get(st.source_id, "unknown"), st))

    conn.close()

    # Pick 10 diverse sample steps across sources & signals
    chosen_samples: list[tuple[str, str, steps.Step]] = []
    seen_pairs: set[tuple[str, str | None]] = set()
    sample_pool.sort(key=lambda item: (0 if item[2].signal else 1, -len(item[2].hindsight)))
    for item in sample_pool:
        key = (item[0], item[2].signal)
        if key not in seen_pairs:
            seen_pairs.add(key)
            chosen_samples.append(item)
        if len(chosen_samples) >= 10:
            break
    for item in sample_pool:
        if len(chosen_samples) >= 10:
            break
        if item not in chosen_samples:
            chosen_samples.append(item)

    ctx_tokens.sort()
    n_ctx = len(ctx_tokens)
    over_4k = sum(1 for t in ctx_tokens if t > 4096)
    over_8k = sum(1 for t in ctx_tokens if t > 8192)
    over_32k = sum(1 for t in ctx_tokens if t > 32768)
    over_128k = sum(1 for t in ctx_tokens if t > 131072)
    over_1m = sum(1 for t in ctx_tokens if t > 1_048_576)

    sleep_dry = _run_sleep_dry_run(songe_bin, data_dir, timeout_s=20)
    now_eat = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")

    banner = "PRELIMINARY " if preliminary else ""
    lines: list[str] = [
        f"# {banner}Songe Pre-Training Diagnosis (`DIAGNOSIS.md`)",
        "",
        f"- **Generated:** {now_eat}",
        f"- **Status:** {'PRELIMINARY (backfill still running; will be updated to FINAL on completion)' if preliminary else 'FINAL (post-backfill)'}",
        f"- **Store:** `{data_dir}` (`experience.sqlite3`, **{db_size_gib:.2f} GiB**)",
        f"- **Target model label:** `{model}` (Qwen4-35B-A3B native 1M window; practical MLX LoRA training window 4k–32k on zeus 192 GB)",
        f"- **Total exchanges currently stored:** **{total_exchanges:,}** ({unflushed_exchanges:,} from an interrupted runaway 5,782-turn `omp` session prior to adding `--max-turns-per-session 300`)",
        f"- **Deep step-extraction sample analyzed:** {len(sampled_sessions):,} sessions / {total_sampled_exchanges:,} exchanges (streamed per-session in bounded memory)",
        "",
        "## Headline Pre-Training Risks Discovered (Actionable Before Any Training)",
        "",
        "1. **`Store.exchanges()` RAM blowup on full archive:** Loading 161,670 exchanges (2.4 GiB SQLite) via `songe.log.Store.exchanges()` expanded to **>24 GiB RSS** in Python before finishing because `parts.unpack` materializes full prefix message arrays per turn. Before running `songe sleep` on the full multi-hundred-thousand-turn corpus, we should either (a) filter/window the training slice (e.g. recent 60–90 days or curated sessions) or (b) stream `Store.exchanges()` per conversation.",
        "2. **Runaway multi-thousand-turn sessions:** One single `omp` session had **5,782 assistant turns**, stalling O(N²) prefix packing for 21 minutes and contributing 5,782 unflushed rows. We added `--max-turns-per-session 300` to `songe import` so future imports cap runaway loops cleanly.",
        "3. **Codex volume & projected backfill time:** Terminus Codex is **7.85 GiB** (7.0 GiB `sessions` + 849 MiB `archived_sessions`) across **241 files** (~33 MiB/file, ~750 turns/session), plus **833 MiB** on Z840. With `--max-turns-per-session 300`, Terminus Codex projects to **~5–8 min** (~50k–72k exchanges); uncapped (~750 turns/session, O(N²) prefix packing) would project to **~25–45 min** (~180k exchanges).",
        "",
        "## 1. Per-Source Coverage, Volume & Hygiene",
        "",
        "| Source | Backfill Status | Sessions in Store | Assistant Turns in Store | Avg Tok/Turn (sampled) | Projected Total Tokens | Duplicates | Redactions | Parse Errors | Empty | Interrupted |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    expected_sources = ["claude", "omp", "pi", "codex", "agy", "opencode", "archive"]
    for src in expected_sources:
        s_cnt = sessions_by_source.get(src, 0)
        t_cnt = turns_by_source.get(src, 0)
        st_n = sampled_turns_by_source.get(src, 0)
        avg_tok = int(tokens_by_source[src] / st_n) if st_n else 0
        proj_tok = avg_tok * t_cnt
        c = agg_source[src]
        if src == "claude" and t_cnt > 0:
            status = "Terminus 100% done (Z840 pending)"
        elif src == "omp" and t_cnt > 0:
            status = f"In progress (~{s_cnt:,} / 7,692 Terminus)"
        elif t_cnt > 0:
            status = "Imported"
        else:
            status = "Queued (not reached yet in active backfill)"
        lines.append(
            f"| `{src}` | {status} | {s_cnt:,} | {t_cnt:,} | {avg_tok:,} | {proj_tok:,} | "
            f"{c['exchanges_skipped_duplicate']:,} | {c['redaction_hits']:,} | "
            f"{c['parse_errors']:,} | {c['empty_turns']:,} | {c['interrupted_turns']:,} |"
        )

    lines.extend(["", "### Top Source Models Tagged in Store", ""])
    for src in expected_sources:
        if models_by_source[src]:
            top = ", ".join(f"`{m}` ({cnt:,})" for m, cnt in models_by_source[src].most_common(5))
            lines.append(f"- **{src}:** {top}")

    lines.extend(
        [
            "",
            "## 2. Step Reconstruction, Hindsight & Prefix-Link Integrity (Sampled Sessions)",
            "",
            f"- **Exchanges analyzed:** {total_sampled_exchanges:,} → **Reconstructed steps:** {total_extracted_steps:,}",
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
            "Estimated prompt context tokens per exchange (`len(json(messages)) / 4`) across sampled sessions:",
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

    for idx, (src, smodel, st) in enumerate(chosen_samples, 1):
        last_ctx = st.context[-1] if st.context else {}
        tool_names = [t.get("function", {}).get("name", "") for t in (st.tools or [])]
        hindsight_preview = [
            {"role": m.get("role"), "content": _truncate(str(m.get("content", "")), 180)}
            for m in (st.hindsight or [])[:2]
        ]
        sample_obj = {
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
        lines.extend(
            [
                f"### Sample {idx} (`{src}` · `{smodel}` · signal=`{st.signal}`)",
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
    parser.add_argument("--max-sessions", type=int, default=400)
    args = parser.parse_args(argv)
    diagnose(
        data_dir=args.data_dir.expanduser().resolve(),
        model=args.model,
        import_reports=[p.expanduser().resolve() for p in args.report],
        output_md=args.output.expanduser().resolve(),
        songe_bin=args.songe_bin,
        preliminary=args.preliminary,
        max_sessions_to_extract=args.max_sessions,
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
