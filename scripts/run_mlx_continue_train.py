#!/usr/bin/env python3
"""Continue-train a harness-hub Qwen4-35B-A3B r=32 LoRA adapter on zeus MLX.

Reads lora_parameters from the initial adapter_config.json so shapes/keys match
exactly, writes a reproducible train_config.yaml, runs `python -m mlx_lm lora`,
tees output to train.log, and writes a structured run_summary.json with Iter 0
vs final validation loss, throughput, and peak memory.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def build_yaml(cfg: dict[str, Any]) -> str:
    """Minimal deterministic YAML serializer (no PyYAML dependency required)."""
    lines: list[str] = []
    for k, v in cfg.items():
        if isinstance(v, dict):
            lines.append(f"{k}:")
            for sk, sv in v.items():
                if isinstance(sv, list):
                    lines.append(f"  {sk}:")
                    for item in sv:
                        lines.append(f"    - {json.dumps(item)}")
                else:
                    lines.append(f"  {sk}: {json.dumps(sv)}")
        elif isinstance(v, list):
            lines.append(f"{k}:")
            for item in v:
                lines.append(f"  - {json.dumps(item)}")
        elif isinstance(v, bool):
            lines.append(f"{k}: {'true' if v else 'false'}")
        elif v is None:
            continue
        else:
            lines.append(f"{k}: {json.dumps(v)}")
    return "\n".join(lines) + "\n"


VAL_RE = re.compile(
    r"(?:Iter\s+(\d+):\s+Val loss\s+([0-9.]+|nan),\s+Val took\s+([0-9.]+)s|^\s*(\d+)\s+val\s+([0-9.]+|nan)\s+([0-9.]+)s)"
)
TRAIN_RE = re.compile(
    r"(?:Iter\s+(\d+):\s+Train loss\s+([0-9.]+),.*?Tokens/sec\s+([0-9.]+),.*?Peak mem\s+([0-9.]+)\s+GB"
    r"|^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9,]+))"
)


def filter_jsonl_by_token_len(
    in_path: Path,
    out_path: Path,
    tokenizer: Any,
    max_tokens: int,
) -> tuple[int, int]:
    """Keep only rows whose exact chat-templated length is <= max_tokens (prevents 0-token NaN)."""
    kept = 0
    dropped = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            msgs = rec.get("messages") or []
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                dropped += 1
                continue
            toks = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            if isinstance(toks, dict) or hasattr(toks, "input_ids"):
                toks = toks["input_ids"]
            if len(toks) <= max_tokens:
                fout.write(line)
                kept += 1
            else:
                dropped += 1
    return kept, dropped


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Continue-train harness-hub Qwen4 LoRA on MLX")
    p.add_argument("--harness", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--init-adapter", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--steps-per-report", type=int, default=5)
    p.add_argument("--steps-per-eval", type=int, default=25)
    p.add_argument("--val-batches", type=int, default=-1)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N consecutive non-improving evals (0=off)")
    p.add_argument("--resume-file", type=Path, default=None, help="Explicit adapter safetensors file to resume from")
    p.add_argument("--strict-filter-tokens", action="store_true", help="Exact-tokenizer filter rows > max_seq_length-64")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    init_cfg_path = args.init_adapter / "adapter_config.json"
    init_weights = args.resume_file if args.resume_file else (args.init_adapter / "adapters.safetensors")
    if not init_cfg_path.exists() or not init_weights.exists():
        raise FileNotFoundError(f"Missing init adapter files under {args.init_adapter} / {init_weights}")

    data_dir = args.data
    if args.strict_filter_tokens:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
        filtered_dir = args.out_dir / "filtered_data"
        cap = max(256, args.max_seq_length - 64)
        k_tr, d_tr = filter_jsonl_by_token_len(args.data / "train.jsonl", filtered_dir / "train.jsonl", tok, cap)
        k_va, d_va = filter_jsonl_by_token_len(args.data / "valid.jsonl", filtered_dir / "valid.jsonl", tok, cap)
        print(f"[strict-filter <= {cap} tok] train: kept={k_tr} dropped={d_tr} | valid: kept={k_va} dropped={d_va}", flush=True)
        data_dir = filtered_dir

    init_cfg = json.loads(init_cfg_path.read_text(encoding="utf-8"))
    lora_params = init_cfg.get("lora_parameters") or {}
    if not lora_params.get("keys"):
        raise ValueError(f"init adapter_config.json missing lora_parameters.keys: {init_cfg}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = {
        "model": str(args.model),
        "train": True,
        "data": str(data_dir),
        "fine_tune_type": init_cfg.get("fine_tune_type", "lora"),
        "optimizer": "adamw",
        "mask_prompt": True,
        "num_layers": int(init_cfg.get("num_layers", -1)),
        "batch_size": args.batch_size,
        "grad_accumulation_steps": args.grad_accum,
        "iters": args.iters,
        "val_batches": args.val_batches,
        "learning_rate": args.lr,
        "steps_per_report": args.steps_per_report,
        "steps_per_eval": args.steps_per_eval,
        "save_every": args.save_every,
        "max_seq_length": args.max_seq_length,
        "grad_checkpoint": True,
        "seed": args.seed,
        "adapter_path": str(args.out_dir),
        "resume_adapter_file": str(init_weights),
        "lora_parameters": {
            "rank": int(lora_params["rank"]),
            "dropout": float(lora_params.get("dropout", 0.0)),
            "scale": float(lora_params["scale"]),
            "keys": list(lora_params["keys"]),
        },
    }
    cfg_path = args.out_dir / "train_config.yaml"
    cfg_path.write_text(build_yaml(train_cfg), encoding="utf-8")

    cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(cfg_path)]
    log_path = args.out_dir / "train.log"
    t0 = time.monotonic()

    val_points: list[dict[str, Any]] = []
    train_points: list[dict[str, Any]] = []
    peak_mem_gb = 0.0
    best_val_loss = float("inf")
    best_val_iter: int | None = None
    no_improve_evals = 0
    early_stopped = False

    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            logf.write(line)
            logf.flush()
            if re.search(r"\bnan\b", line.lower()):
                print("\n[nan-guard] Detected NaN in training/eval output; aborting immediately (L7/L9).", flush=True)
                proc.terminate()
                break
            mv = VAL_RE.search(line)
            if mv:
                it = int(mv.group(1) or mv.group(4))
                vl_s = mv.group(2) or mv.group(5)
                vs = float(mv.group(3) or mv.group(6))
                if vl_s != "nan":
                    vl = float(vl_s)
                    val_points.append({"iter": it, "val_loss": vl, "val_s": vs})
                    if vl < best_val_loss:
                        best_val_loss = vl
                        best_val_iter = it
                        no_improve_evals = 0
                        # Snapshot latest saved adapter as best_adapters.safetensors if present
                        ckpt = args.out_dir / f"{it:07d}_adapters.safetensors"
                        if ckpt.exists():
                            shutil.copy2(ckpt, args.out_dir / "best_adapters.safetensors")
                    else:
                        no_improve_evals += 1
                        if args.early_stop_patience > 0 and no_improve_evals >= args.early_stop_patience:
                            early_stopped = True
                            print(
                                f"\n[early-stop] No val_loss improvement for {no_improve_evals} evals "
                                f"(best={best_val_loss:.4f} at iter {best_val_iter}); stopping cleanly.",
                                flush=True,
                            )
                            proc.terminate()
                            break
            if "save " in line and best_val_iter is not None:
                ckpt = args.out_dir / f"{best_val_iter:07d}_adapters.safetensors"
                if ckpt.exists():
                    shutil.copy2(ckpt, args.out_dir / "best_adapters.safetensors")
            mt = TRAIN_RE.search(line)
            if mt:
                if mt.group(1):
                    mem = float(mt.group(4))
                    peak_mem_gb = max(peak_mem_gb, mem)
                    train_points.append(
                        {
                            "iter": int(mt.group(1)),
                            "train_loss": float(mt.group(2)),
                            "tok_per_s": float(mt.group(3)),
                            "peak_mem_gb": mem,
                        }
                    )
                else:
                    train_points.append(
                        {
                            "iter": int(mt.group(5)),
                            "train_loss": float(mt.group(6)),
                            "tok_per_s": float(mt.group(7)),
                            "peak_mem_gb": 0.0,
                        }
                    )
        rc = proc.wait()

    elapsed_s = round(time.monotonic() - t0, 2)
    val_start = val_points[0]["val_loss"] if val_points else None
    val_end = val_points[-1]["val_loss"] if val_points else None
    val_best = min((v["val_loss"] for v in val_points), default=None)
    avg_tok_s = (
        round(sum(t["tok_per_s"] for t in train_points) / len(train_points), 1) if train_points else None
    )

    summary = {
        "harness": args.harness,
        "model": str(args.model),
        "init_adapter": str(args.init_adapter),
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "returncode": rc,
        "elapsed_s": elapsed_s,
        "iters": args.iters,
        "max_seq_length": args.max_seq_length,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "lora_parameters": train_cfg["lora_parameters"],
        "val_loss_start": val_start,
        "val_loss_end": val_end,
        "val_loss_best": val_best,
        "best_val_iter": best_val_iter,
        "early_stopped": early_stopped,
        "val_loss_delta": round(val_end - val_start, 4) if (val_start is not None and val_end is not None) else None,
        "avg_train_tok_per_s": avg_tok_s,
        "peak_mem_gb": peak_mem_gb,
        "val_points": val_points,
    }
    (args.out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== RUN SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
