#!/usr/bin/env python3
"""Build harness-tagged unified MLX-LoRA train/valid datasets (plus per-harness eval slices)
and convert MLX LoRA adapters into BF16-mergeable PEFT-compatible safetensors + adapter_config.json.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

HARNESS_TAG_MAP = {
    "claude": "claude-code",
    "codex": "codex",
    "omp": "omp",
    "pi": "pi",
    "agy": "agy",
    "opencode": "opencode",
    "archive": "chat",
}


def tag_messages(messages: list[dict[str, Any]], source: str) -> tuple[str, list[dict[str, Any]]]:
    harness = HARNESS_TAG_MAP.get(source, source)
    sys_tag = f"[harness={harness}]"
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        if sys_tag not in str(out[0].get("content") or ""):
            out[0]["content"] = f"{sys_tag}\n{out[0].get('content') or ''}".strip()
    else:
        out.insert(0, {"role": "system", "content": sys_tag})
    return harness, out


def fit_messages_tail(messages: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]] | None:
    """Keep system message + most recent turns (always preserving final assistant turn) within max_chars."""
    if max_chars <= 0:
        return messages
    if not messages or messages[-1].get("role") != "assistant":
        return None
    sys_msg: list[dict[str, Any]] = []
    rest = messages
    if messages[0].get("role") == "system":
        s = dict(messages[0])
        sc = str(s.get("content") or "")
        if len(sc) > max_chars // 4:
            s["content"] = sc[: max_chars // 4]
        sys_msg = [s]
        rest = messages[1:]

    budget = max_chars - sum(len(str(m.get("content") or "")) for m in sys_msg)
    if budget < 256 or not rest:
        return None

    # Always keep the final assistant message (truncate only if absurdly huge)
    final_asst = dict(rest[-1])
    ac = str(final_asst.get("content") or "")
    if not ac.strip():
        return None
    if len(ac) > budget // 2:
        final_asst["content"] = ac[: budget // 2]
    kept_rev = [final_asst]
    used = len(str(final_asst.get("content") or ""))

    for m in reversed(rest[:-1]):
        mc = str(m.get("content") or "")
        rem = budget - used
        if rem < 128:
            break
        if len(mc) <= rem:
            kept_rev.append(dict(m))
            used += len(mc)
        elif len(kept_rev) == 1:
            # Ensure at least one prompt turn precedes the assistant completion
            m2 = dict(m)
            m2["content"] = mc[-rem:]
            kept_rev.append(m2)
            used += rem
            break
        else:
            break

    if len(kept_rev) < 2:
        return None
    return sys_msg + list(reversed(kept_rev))


def build_datasets(
    shards_dir: Path,
    out_dir: Path,
    seed: int = 42,
    harness_filter: str | None = None,
    max_chars: int = 0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_harness_dir = out_dir / "valid_by_harness"
    by_harness_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for zst in sorted(shards_dir.glob("shard-*.jsonl.zst")):
        proc = subprocess.run(["zstd", "-dc", str(zst)], capture_output=True, text=True, check=True)
        for line in proc.stdout.splitlines():
            if line.strip():
                records.append(json.loads(line))

    # Merge any hindsight-distilled corrections from Step 3 (odin Saber pass) with weight=3
    hindsight_path = shards_dir / "hindsight_distilled.jsonl"
    hindsight_added = 0
    if hindsight_path.exists():
        for line in hindsight_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            item["weight"] = 3
            records.append(item)
            hindsight_added += 1

    if harness_filter:
        records = [
            r for r in records if HARNESS_TAG_MAP.get(r.get("source", "chat"), r.get("source", "chat")) == harness_filter
        ]

    # 95/5 split by original conversation (never split a conversation across train & valid)
    rng = random.Random(seed)
    convs = sorted({r["conversation"] for r in records})
    rng.shuffle(convs)
    val_convs = set(convs[: max(1, int(round(len(convs) * 0.05)))])

    train_counts: Counter = Counter()
    valid_counts: Counter = Counter()
    valid_by_harness: dict[str, list[str]] = {}

    with (
        (out_dir / "train.jsonl").open("w", encoding="utf-8") as f_tr,
        (out_dir / "valid.jsonl").open("w", encoding="utf-8") as f_va,
    ):
        for rec in records:
            harness, tagged = tag_messages(rec["messages"], rec.get("source", "chat"))
            if max_chars > 0:
                fitted = fit_messages_tail(tagged, max_chars)
                if fitted is None:
                    continue
                tagged = fitted
            line = json.dumps({"messages": tagged}, ensure_ascii=False) + "\n"
            if rec["conversation"] in val_convs:
                f_va.write(line)
                valid_counts[harness] += 1
                valid_by_harness.setdefault(harness, []).append(line)
            else:
                w = int(rec.get("weight", 1))
                for _ in range(max(1, w)):
                    f_tr.write(line)
                    train_counts[harness] += 1

    for harness, lines in valid_by_harness.items():
        (by_harness_dir / f"{harness}.jsonl").write_text("".join(lines), encoding="utf-8")

    summary = {
        "total_records": len(records),
        "hindsight_distilled_added": hindsight_added,
        "train_rows_by_harness": dict(train_counts),
        "valid_rows_by_harness": dict(valid_counts),
        "train_total": sum(train_counts.values()),
        "valid_total": sum(valid_counts.values()),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def convert_mlx_to_peft(
    mlx_adapter_dir: Path,
    peft_out_dir: Path,
    *,
    base_model: str = "Qwen/Qwen4-35B-A3B",
    rank: int = 16,
    alpha: float = 32.0,
) -> dict[str, Any]:
    """Convert MLX LoRA adapters.safetensors into BF16-mergeable PEFT format."""
    from safetensors.numpy import load_file, save_file

    peft_out_dir.mkdir(parents=True, exist_ok=True)
    src_file = mlx_adapter_dir / "adapters.safetensors"
    if not src_file.exists():
        raise FileNotFoundError(f"Missing MLX adapter weights at {src_file}")

    mlx_cfg_path = mlx_adapter_dir / "adapter_config.json"
    mlx_cfg = json.loads(mlx_cfg_path.read_text(encoding="utf-8")) if mlx_cfg_path.exists() else {}
    lora_params = mlx_cfg.get("lora_parameters") or {}
    r = int(lora_params.get("rank", rank))
    scale = float(lora_params.get("scale", alpha / max(1, r)))
    lora_alpha = round(scale * r, 4)

    tensors = load_file(str(src_file))
    peft_tensors: dict[str, Any] = {}
    target_modules: set[str] = set()

    for key, arr in tensors.items():
        # MLX keys: model.layers.11.self_attn.q_proj.lora_a (shape [in, r])
        # PEFT keys (Qwen4-35B-A3B): base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_A.weight (shape [r, in])
        if key.endswith(".lora_a"):
            stem = key[: -len(".lora_a")]
            target_modules.add(stem.split(".")[-1])
            peft_stem = stem.replace("model.layers.", "model.language_model.layers.", 1)
            peft_key = f"base_model.model.{peft_stem}.lora_A.weight"
            peft_tensors[peft_key] = arr.T.copy()
        elif key.endswith(".lora_b"):
            stem = key[: -len(".lora_b")]
            target_modules.add(stem.split(".")[-1])
            peft_stem = stem.replace("model.layers.", "model.language_model.layers.", 1)
            peft_key = f"base_model.model.{peft_stem}.lora_B.weight"
            peft_tensors[peft_key] = arr.T.copy()
        else:
            peft_tensors[key] = arr

    save_file(peft_tensors, str(peft_out_dir / "adapter_model.safetensors"))
    peft_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": float(lora_params.get("dropout", 0.0)),
        "target_modules": sorted(target_modules),
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "songe_harnesses": sorted(set(HARNESS_TAG_MAP.values())),
        "source_mlx_config": mlx_cfg,
    }
    (peft_out_dir / "adapter_config.json").write_text(json.dumps(peft_config, indent=2), encoding="utf-8")
    return peft_config


def convert_peft_to_mlx(peft_dir: Path, mlx_out_dir: Path) -> dict[str, Any]:
    """Convert a PEFT harness-hub Qwen4-35B-A3B adapter into MLX adapters.safetensors + adapter_config.json."""
    from safetensors.numpy import load_file, save_file

    mlx_out_dir.mkdir(parents=True, exist_ok=True)
    src_file = peft_dir / "adapter_model.safetensors"
    if not src_file.exists():
        raise FileNotFoundError(f"Missing PEFT adapter weights at {src_file}")

    peft_cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(peft_cfg.get("r", 32))
    alpha = float(peft_cfg.get("lora_alpha", 64.0))
    scale = round(alpha / max(1, r), 6)

    tensors = load_file(str(src_file))
    mlx_tensors: dict[str, Any] = {}
    keys_set: set[str] = set()
    for key, arr in tensors.items():
        clean = key
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        clean = clean.replace("model.language_model.layers.", "model.layers.", 1)
        if clean.endswith(".lora_A.weight"):
            stem = clean[: -len(".lora_A.weight")]
            keys_set.add(".".join(stem.split(".")[-2:]))
            mlx_tensors[f"{stem}.lora_a"] = arr.T.copy()
        elif clean.endswith(".lora_B.weight"):
            stem = clean[: -len(".lora_B.weight")]
            keys_set.add(".".join(stem.split(".")[-2:]))
            mlx_tensors[f"{stem}.lora_b"] = arr.T.copy()
        else:
            mlx_tensors[clean] = arr

    save_file(mlx_tensors, str(mlx_out_dir / "adapters.safetensors"))
    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": -1,
        "lora_parameters": {
            "rank": r,
            "dropout": float(peft_cfg.get("lora_dropout", 0.0)),
            "scale": scale,
            "keys": sorted(keys_set),
        },
        "source_peft_dir": str(peft_dir),
    }
    (mlx_out_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2), encoding="utf-8")
    return mlx_cfg


def convert_messages_to_pmetal_pr(
    in_jsonl: Path,
    out_jsonl: Path,
) -> dict[str, Any]:
    """Convert OpenAI messages JSONL to PMetal prompt/response JSONL using Qwen chat markers.

    Guarantees non-empty assistant response tokens for response-only loss masking
    (`--prompt-column prompt --response-column response`) without Jinja {% generation %} errors.
    """
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    with in_jsonl.open("r", encoding="utf-8") as fin, out_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            msgs = rec.get("messages") or []
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                skipped += 1
                continue
            resp = str(msgs[-1].get("content") or "").strip()
            if not resp:
                skipped += 1
                continue
            prompt_parts: list[str] = []
            for m in msgs[:-1]:
                role = m.get("role", "user")
                content = str(m.get("content") or "")
                prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            prompt_parts.append("<|im_start|>assistant\n")
            fout.write(
                json.dumps(
                    {"prompt": "".join(prompt_parts), "response": f"{resp}<|im_end|>\n"},
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    return {"in": str(in_jsonl), "out": str(out_jsonl), "written": written, "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build harness-tagged LoRA dataset & convert PEFT <-> MLX")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ds = sub.add_parser("dataset")
    p_ds.add_argument("--shards-dir", type=Path, required=True)
    p_ds.add_argument("--out-dir", type=Path, required=True)
    p_ds.add_argument("--seed", type=int, default=42)
    p_ds.add_argument("--harness", default=None, help="Optional harness filter (e.g. omp, codex, pi, opencode)")
    p_ds.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="Optional tail-preserving char budget per example (keeps system + recent context + full assistant turn)",
    )

    p_conv = sub.add_parser("to-peft")
    p_conv.add_argument("--mlx-dir", type=Path, required=True)
    p_conv.add_argument("--peft-dir", type=Path, required=True)
    p_conv.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    p_conv.add_argument("--rank", type=int, default=32)
    p_conv.add_argument("--alpha", type=float, default=64.0)

    p_from = sub.add_parser("from-peft")
    p_from.add_argument("--peft-dir", type=Path, required=True)
    p_from.add_argument("--mlx-dir", type=Path, required=True)

    p_pm = sub.add_parser("to-pmetal")
    p_pm.add_argument("--in-jsonl", type=Path, required=True)
    p_pm.add_argument("--out-jsonl", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "dataset":
        print(
            json.dumps(
                build_datasets(
                    args.shards_dir,
                    args.out_dir,
                    seed=args.seed,
                    harness_filter=args.harness,
                    max_chars=args.max_chars,
                ),
                indent=2,
            )
        )
    elif args.cmd == "to-peft":
        print(
            json.dumps(
                convert_mlx_to_peft(
                    args.mlx_dir, args.peft_dir, base_model=args.base_model, rank=args.rank, alpha=args.alpha
                ),
                indent=2,
            )
        )
    elif args.cmd == "from-peft":
        print(json.dumps(convert_peft_to_mlx(args.peft_dir, args.mlx_dir), indent=2))
    elif args.cmd == "to-pmetal":
        print(json.dumps(convert_messages_to_pmetal_pr(args.in_jsonl, args.out_jsonl), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
