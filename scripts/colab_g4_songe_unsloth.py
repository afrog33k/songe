#!/usr/bin/env python3
"""Unsloth BF16 LoRA speed probe & continue-trainer for Qwen4-35B-A3B on Colab G4.

Follows unsloth.ai/docs/models/qwen4/train + specdec RUNBOOK caches:
- UNSLOTH_MOE_BACKEND=grouped_mm
- BF16 base Qwen/Qwen4-35B-A3B (with offload_layers='auto' for 96 GB G4 VRAM + engram RAM)
- Resumes from existing PEFT adapter (harness-hub / omp-v2-iter20, r=32, alpha=64, 10 full-attn layers)
- Sequence packing at max_seq_length=8192
- Reports exact tok/s, s/iter, peak_mem_gb, and held-out val_loss every 25 steps with early stopping.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("UNSLOTH_MOE_BACKEND", "grouped_mm")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/content/inductor_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")


def load_jsonl_messages(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Unsloth BF16 LoRA probe/train for Qwen4-35B-A3B on Colab G4")
    p.add_argument("--mode", choices=["probe", "train"], default="probe")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--init-peft", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--eval-steps", type=int, default=25)
    p.add_argument("--patience", type=int, default=2)
    args = p.parse_args(argv)

    import torch
    import unsloth  # noqa: F401
    from datasets import Dataset
    from peft import PeftModel
    from transformers import EarlyStoppingCallback, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()

    # Try Unsloth FastLanguageModel BF16 with offload_layers='auto' (per unsloth.ai/docs/models/qwen4/train)
    load_kwargs: dict[str, Any] = {
        "model_name": args.model,
        "max_seq_length": args.max_seq_length,
        "dtype": torch.bfloat16,
        "load_in_4bit": False,
        "trust_remote_code": True,
    }
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs, offload_layers="auto")
    except TypeError:
        model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)

    # Load existing PEFT adapter (omp-v2-iter20 / harness-hub r=32 alpha=64) in trainable mode
    model = PeftModel.from_pretrained(model, str(args.init_peft), is_trainable=True)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    load_s = time.perf_counter() - t_load
    model.print_trainable_parameters()

    train_rows = load_jsonl_messages(args.data_dir / "train.jsonl")
    valid_rows = load_jsonl_messages(args.data_dir / "valid.jsonl")

    def to_text(rows: list[dict[str, Any]]) -> Dataset:
        texts = []
        for r in rows:
            txt = tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            texts.append({"text": txt})
        return Dataset.from_list(texts)

    train_ds = to_text(train_rows)
    valid_ds = to_text(valid_rows)

    step_times: list[float] = []
    step_tokens: list[int] = []

    class SpeedCallback(TrainerCallback):
        def __init__(self) -> None:
            self.t_step = 0.0

        def on_step_begin(self, _args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            torch.cuda.synchronize()
            self.t_step = time.perf_counter()

        def on_step_end(self, _args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            torch.cuda.synchronize()
            dt = time.perf_counter() - self.t_step
            toks = args.batch_size * args.grad_accum * args.max_seq_length
            step_times.append(dt)
            step_tokens.append(toks)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"[g4] step={state.global_step} s/iter={dt:.2f} tok/s={toks / max(dt, 1e-6):.1f} peak_mem_gb={peak_gb:.2f}",
                flush=True,
            )

    is_train = args.mode == "train"
    sft_cfg = SFTConfig(
        output_dir=str(args.out_dir),
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=1,
        eval_strategy="steps" if is_train else "no",
        eval_steps=args.eval_steps if is_train else None,
        save_strategy="steps" if is_train else "no",
        save_steps=args.eval_steps if is_train else 999999,
        load_best_model_at_end=is_train,
        metric_for_best_model="eval_loss" if is_train else None,
        greater_is_better=False,
        optim="adamw_8bit",
        warmup_steps=min(5, args.max_steps // 4),
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    callbacks: list[TrainerCallback] = [SpeedCallback()]
    if is_train:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.patience))

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=valid_ds if is_train else None,
        args=sft_cfg,
        callbacks=callbacks,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_res = trainer.train()
    elapsed_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    if is_train:
        peft_dir = args.out_dir / "peft_best"
        trainer.model.save_pretrained(str(peft_dir))
        tokenizer.save_pretrained(str(peft_dir))

    # Warm-step stats (exclude step 1 compile/warmup if >=3 steps)
    warm_times = step_times[1:] if len(step_times) >= 3 else step_times
    warm_toks = step_tokens[1:] if len(step_tokens) >= 3 else step_tokens
    avg_s_iter = sum(warm_times) / max(1, len(warm_times))
    avg_tok_s = sum(warm_toks) / max(1e-6, sum(warm_times))

    summary = {
        "mode": args.mode,
        "model": args.model,
        "init_peft": str(args.init_peft),
        "max_seq_length": args.max_seq_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_steps": args.max_steps,
        "load_s": round(load_s, 2),
        "elapsed_s": round(elapsed_s, 2),
        "warm_s_per_iter": round(avg_s_iter, 2),
        "warm_tok_per_s": round(avg_tok_s, 1),
        "peak_mem_gb": round(peak_gb, 2),
        "train_loss": getattr(train_res, "training_loss", None),
        "step_times": [round(x, 2) for x in step_times],
    }
    (args.out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== G4 SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
