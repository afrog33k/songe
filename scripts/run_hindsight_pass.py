#!/usr/bin/env python3
"""Conversation-ordered hindsight distillation pass against Saber Qwen4-35B-A3B on odin.

Enforces TARGET MODEL hard rule (verifies /v1/models == Qwen4-35B-A3B before any request),
walks steps strictly in (conversation, turn_pos) order to keep prefix/KV cache warm,
and logs unique-vs-total prefill tokens, cache hit rate, tok/s, and wall time.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx


def verify_target_model(base_url: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/models"
    resp = httpx.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json().get("data") or []
    if not data:
        raise RuntimeError(f"No models served at {url}")
    model_info = data[0]
    mid = str(model_info.get("id") or "")
    if "qwen4-35b-a3b" not in mid.lower():
        raise RuntimeError(f"TARGET MODEL VIOLATION: {url} serves {mid!r}, expected Qwen4-35B-A3B")
    return model_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run conversation-ordered hindsight pass on odin Saber")
    parser.add_argument("--base-url", default="http://10.0.0.31:8322/v1")
    parser.add_argument("--queue", type=Path, default=Path("/srv/horde-ssd/songe-t3114/v1-shards/review_queue.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("/srv/horde-ssd/songe-t3114/v1-shards/hindsight_distilled.jsonl"))
    parser.add_argument("--metrics-out", type=Path, default=Path("/srv/horde-ssd/songe-t3114/v1-shards/hindsight_metrics.json"))
    parser.add_argument("--max-items", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--source", default=None, help="Optional comma-separated source filter (e.g. omp)")
    args = parser.parse_args(argv)

    model_info = verify_target_model(args.base_url)
    model_id = model_info["id"]
    print(f"[hindsight] Verified endpoint {args.base_url}: model={model_id} root={model_info.get('root')}", flush=True)

    items = [
        json.loads(line)
        for line in args.queue.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.source:
        allowed = {s.strip() for s in args.source.split(",") if s.strip()}
        items = [r for r in items if r.get("source") in allowed]
    # Strictly conversation-ordered for maximum KV/prefix cache reuse
    items.sort(key=lambda r: (r["conversation"], r["turn_pos"]))
    items = items[: args.max_items]
    print(f"[hindsight] Processing {len(items)} conversation-ordered high-signal steps...", flush=True)

    t0 = time.monotonic()
    total_prompt_tok = 0
    total_cached_tok = 0
    total_comp_tok = 0
    unique_conv_tok: dict[str, int] = {}
    ok = 0
    errors = 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=180) as client, args.out.open("w", encoding="utf-8") as fh:
        for idx, item in enumerate(items, 1):
            conv = item["conversation"]
            msgs = list(item["messages"][:-1])  # context up to the assistant action
            hindsight_note = json.dumps(item.get("hindsight_tail") or [], ensure_ascii=False)[:1200]
            # Append concise hindsight teacher prompt at the tail so the entire prefix stays cache-hot
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"[Hindsight signal: {item['signal']}. Observed outcome: {hindsight_note}]\n"
                        "Given this outcome, provide the corrected, concise assistant response or tool call "
                        "that avoids the error and directly solves the task."
                    ),
                }
            )
            try:
                r = client.post(
                    args.base_url.rstrip("/") + "/chat/completions",
                    json={
                        "model": model_id,
                        "messages": msgs,
                        "max_tokens": args.max_tokens,
                        "temperature": 0.2,
                    },
                )
                r.raise_for_status()
                body = r.json()
                choice_msg = (body.get("choices") or [{}])[0].get("message") or {}
                content = str(choice_msg.get("content") or "").strip()
                usage = body.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
                total_prompt_tok += pt
                total_cached_tok += cached
                total_comp_tok += ct
                if pt > unique_conv_tok.get(conv, 0):
                    unique_conv_tok[conv] = pt
                if content:
                    out_msgs = list(item["messages"][:-1]) + [{"role": "assistant", "content": content}]
                    fh.write(
                        json.dumps(
                            {
                                "step_id": item["step_id"],
                                "conversation": conv,
                                "source": item["source"],
                                "signal": item["signal"],
                                "messages": out_msgs,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    ok += 1
            except Exception as exc:
                errors += 1
                print(f"[hindsight] item {idx} error: {exc}", flush=True)
            if idx % 20 == 0 or idx == len(items):
                elapsed = max(0.1, time.monotonic() - t0)
                hit_pct = 100.0 * total_cached_tok / max(1, total_prompt_tok)
                print(
                    f"[hindsight] {idx}/{len(items)} ok={ok} err={errors} "
                    f"prompt={total_prompt_tok:,} cached={total_cached_tok:,} ({hit_pct:.1f}%) "
                    f"gen={total_comp_tok / elapsed:.1f} tok/s",
                    flush=True,
                )

    elapsed = max(0.1, time.monotonic() - t0)
    metrics = {
        "endpoint": args.base_url,
        "model_id": model_id,
        "model_root": model_info.get("root"),
        "max_model_len": model_info.get("max_model_len"),
        "items_total": len(items),
        "ok": ok,
        "errors": errors,
        "total_prompt_tokens": total_prompt_tok,
        "unique_conv_tokens": sum(unique_conv_tok.values()),
        "total_cached_tokens": total_cached_tok,
        "cache_hit_rate_pct": round(100.0 * total_cached_tok / max(1, total_prompt_tok), 2),
        "total_completion_tokens": total_comp_tok,
        "gen_tok_per_s": round(total_comp_tok / elapsed, 2),
        "elapsed_s": round(elapsed, 1),
    }
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
