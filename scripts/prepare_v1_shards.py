#!/usr/bin/env python3
"""Select v1 <=32k hindsight slice, pre-tokenize once on z840 with Qwen4-35B-A3B tokenizer,
and write zstd-compressed shards + conversation-ordered review queue + MLX LoRA train/valid JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from songe import parts, steps


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _format_step_messages(st: steps.Step) -> list[dict[str, Any]]:
    """Render a Step into clean OpenAI chat messages (context + assistant action) for tokenization."""
    msgs: list[dict[str, Any]] = []
    for m in st.context:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if m.get("tool_calls"):
            tc_text = json.dumps(m["tool_calls"], ensure_ascii=False)
            content = f"{content}\n<tool_calls>{tc_text}</tool_calls>".strip()
        if role == "tool":
            role = "user"
            content = f"<tool_response>{content}</tool_response>"
        msgs.append({"role": role, "content": content})

    act = st.action or {}
    act_content = act.get("content") or ""
    if not isinstance(act_content, str):
        act_content = json.dumps(act_content, ensure_ascii=False)
    if act.get("tool_calls"):
        tc_text = json.dumps(act["tool_calls"], ensure_ascii=False)
        act_content = f"{act_content}\n<tool_calls>{tc_text}</tool_calls>".strip()
    msgs.append({"role": "assistant", "content": act_content})
    return msgs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare pre-tokenized v1 zstd shards on z840")
    parser.add_argument("--data-dir", type=Path, default=Path("/srv/horde-ssd/songe-t3114/songe-data"))
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path(
            "/srv/horde-sas/models/hf/hub/models--mlx-community--Qwen4-35B-A3B-4bit-text/"
            "snapshots/a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/srv/horde-ssd/songe-t3114/v1-shards"))
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--max-seq-tokens", type=int, default=32768)
    parser.add_argument("--max-sessions-per-source", type=int, default=150)
    parser.add_argument("--max-steps-per-conv", type=int, default=20)
    parser.add_argument("--max-total-steps", type=int, default=4000)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    from tokenizers import Tokenizer  # fast Rust tokenizer, no torch needed

    tok_json = args.tokenizer_dir / "tokenizer.json"
    tok_cfg = args.tokenizer_dir / "tokenizer_config.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Missing tokenizer.json at {tok_json}")
    tokenizer = Tokenizer.from_file(str(tok_json))
    tokenizer_hash = _file_sha256(tok_json)[:16]
    template_hash = _file_sha256(tok_cfg)[:16] if tok_cfg.exists() else "none"
    print(
        f"[v1-shards] Loaded Qwen4-35B-A3B fast tokenizer: tok_hash={tokenizer_hash} tpl_hash={template_hash}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.data_dir / "experience.sqlite3"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row

    # Group exchange IDs by (source, host, session_id)
    session_eids: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for r in conn.execute(
        "SELECT source, host, session_id, exchange_id FROM imported_exchanges ORDER BY exchange_id ASC"
    ):
        session_eids[(r["source"], r["host"], r["session_id"])].append(int(r["exchange_id"]))

    by_source: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for k in session_eids:
        by_source[k[0]].append(k)

    rng = random.Random(args.seed)
    chosen_sessions: list[tuple[str, str, str, list[int]]] = []
    for src in sorted(by_source):
        keys = sorted(by_source[src])
        picked = keys if len(keys) <= args.max_sessions_per_source else rng.sample(keys, args.max_sessions_per_source)
        for k in picked:
            # Keep sessions up to 80 turns for fast, high-signal extraction
            chosen_sessions.append((k[0], k[1], k[2], session_eids[k][:80]))
    rng.shuffle(chosen_sessions)

    print(
        f"[v1-shards] Scanning {len(chosen_sessions):,} stratified sessions across {len(by_source)} sources...",
        flush=True,
    )

    selected_records: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    stats_source: Counter = Counter()
    stats_signal: Counter = Counter()
    total_prefill_tokens = 0
    unique_conv_tokens = 0
    dropped_oversized = 0
    dropped_no_hindsight = 0
    dropped_dup_action = 0

    for idx, (src, host, sid, eids) in enumerate(chosen_sessions, 1):
        if len(selected_records) >= args.max_total_steps:
            break
        ph = ",".join("?" for _ in eids)
        with parts.snapshot(conn):
            cache: dict[str, Any] = {}
            rows = conn.execute(
                f"SELECT * FROM exchanges WHERE id IN ({ph}) ORDER BY id ASC",
                eids,
            ).fetchall()
            ex_list = []
            model_by_eid: dict[int, str] = {}
            for r in rows:
                req = parts.request(conn, r, cache)
                resp = json.loads(r["response"]) if r["response"] else None
                ex = {c: v for c, v in dict(r).items() if c != "refs"} | {
                    "request": req,
                    "response": resp,
                }
                ex_list.append(ex)
                imp = (req.get("metadata") or {}).get("songe_import") or {}
                model_by_eid[ex["id"]] = imp.get("source_model") or "unknown"

        ext = steps.extract(ex_list, public_model=args.model)
        seen_actions: set[str] = set()
        conv_kept = 0
        conv_max_tok = 0

        for turn_pos, st in enumerate(ext):
            if conv_kept >= args.max_steps_per_conv or len(selected_records) >= args.max_total_steps:
                break
            if not st.hindsight:
                dropped_no_hindsight += 1
                continue
            act_key = json.dumps(st.action, sort_keys=True, ensure_ascii=False)
            if act_key in seen_actions:
                dropped_dup_action += 1
                continue
            seen_actions.add(act_key)

            msgs = _format_step_messages(st)
            # Render Qwen chat format for exact token count & pre-tokenized IDs
            rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
            token_ids = tokenizer.encode(rendered).ids
            n_tok = len(token_ids)
            if n_tok > args.max_seq_tokens:
                dropped_oversized += 1
                continue

            sig = st.signal or "none"
            # Oversample weight: user_correction=3, tool_error=2, others=1
            weight = 3 if sig == "user_correction" else (2 if sig == "tool_error" else 1)
            rec = {
                "step_id": st.id,
                "conversation": f"{src}:{host}:{sid}",
                "turn_pos": turn_pos,
                "source": src,
                "source_model": model_by_eid.get(st.source_id, "unknown"),
                "signal": sig,
                "weight": weight,
                "tokenizer_hash": tokenizer_hash,
                "template_hash": template_hash,
                "n_tokens": n_tok,
                "token_ids": token_ids,
                "messages": msgs,
                "hindsight_tail": st.hindsight[:2],
            }
            selected_records.append(rec)
            # Conversation-ordered review item (for odin warm KV-cache hindsight pass)
            if sig in {"user_correction", "tool_error", "loop"}:
                review_queue.append(
                    {
                        "step_id": st.id,
                        "conversation": rec["conversation"],
                        "turn_pos": turn_pos,
                        "source": src,
                        "signal": sig,
                        "n_tokens": n_tok,
                        "messages": msgs,
                        "hindsight_tail": st.hindsight[:2],
                    }
                )
            stats_source[src] += 1
            stats_signal[sig] += 1
            total_prefill_tokens += n_tok
            if n_tok > conv_max_tok:
                conv_max_tok = n_tok
            conv_kept += 1

        unique_conv_tokens += conv_max_tok
        if idx % 50 == 0:
            print(
                f"[v1-shards] {idx}/{len(chosen_sessions)} sessions -> {len(selected_records):,} steps "
                f"(elapsed {time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    conn.close()

    # Write zstd-compressed pre-tokenized shards (keyed by tokenizer_hash + template_hash)
    shard_paths: list[str] = []
    for s_idx in range(0, len(selected_records), args.shard_size):
        chunk = selected_records[s_idx : s_idx + args.shard_size]
        raw_path = args.out_dir / f"shard-{tokenizer_hash}-{s_idx // args.shard_size:04d}.jsonl"
        zst_path = raw_path.with_suffix(".jsonl.zst")
        with raw_path.open("w", encoding="utf-8") as fh:
            for item in chunk:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        subprocess.run(["zstd", "-q", "-f", "--rm", str(raw_path), "-o", str(zst_path)], check=True)
        shard_paths.append(zst_path.name)

    # Write MLX-LoRA ready train.jsonl / valid.jsonl (95/5 split BY CONVERSATION, oversampling applied to train only)
    convs = sorted({r["conversation"] for r in selected_records})
    rng.shuffle(convs)
    val_count = max(1, int(round(len(convs) * 0.05)))
    val_convs = set(convs[:val_count])

    mlx_dir = args.out_dir / "mlx-lora-data"
    mlx_dir.mkdir(parents=True, exist_ok=True)
    train_rows = 0
    valid_rows = 0
    with (
        (mlx_dir / "train.jsonl").open("w", encoding="utf-8") as f_tr,
        (mlx_dir / "valid.jsonl").open("w", encoding="utf-8") as f_va,
    ):
        for rec in selected_records:
            # MLX-LM chat format: {"messages": [...]}
            line = json.dumps({"messages": rec["messages"]}, ensure_ascii=False) + "\n"
            if rec["conversation"] in val_convs:
                f_va.write(line)
                valid_rows += 1
            else:
                for _ in range(rec["weight"]):
                    f_tr.write(line)
                    train_rows += 1

    # Write conversation-ordered review queue for odin warm-cache pass
    review_queue.sort(key=lambda r: (r["conversation"], r["turn_pos"]))
    with (args.out_dir / "review_queue.jsonl").open("w", encoding="utf-8") as fq:
        for item in review_queue:
            fq.write(json.dumps(item, ensure_ascii=False) + "\n")

    manifest = {
        "target_model": args.model,
        "tokenizer_dir": str(args.tokenizer_dir),
        "tokenizer_hash": tokenizer_hash,
        "template_hash": template_hash,
        "max_seq_tokens": args.max_seq_tokens,
        "selected_steps": len(selected_records),
        "train_rows_with_oversample": train_rows,
        "valid_rows": valid_rows,
        "review_queue_steps": len(review_queue),
        "unique_conv_tokens": unique_conv_tokens,
        "total_prefill_tokens": total_prefill_tokens,
        "kv_cache_reuse_factor": round(total_prefill_tokens / max(1, unique_conv_tokens), 2),
        "dropped_oversized": dropped_oversized,
        "dropped_no_hindsight": dropped_no_hindsight,
        "dropped_dup_action": dropped_dup_action,
        "per_source": dict(stats_source),
        "per_signal": dict(stats_signal),
        "shards": shard_paths,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
