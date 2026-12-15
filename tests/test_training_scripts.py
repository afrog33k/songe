"""Unit tests for T-3114 training/export scripts and T-3122 agent-corpus incremental sync."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file


def _load_script(name: str) -> Any:
    path = Path(__file__).resolve().parent.parent / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fit_messages_tail_preserves_system_and_final_assistant() -> None:
    mod = _load_script("export_peft_and_train_data.py")
    msgs = [
        {"role": "system", "content": "[harness=omp]\n" + ("S" * 2000)},
        {"role": "user", "content": "old turn 1 " + ("A" * 3000)},
        {"role": "assistant", "content": "old reply 1 " + ("B" * 3000)},
        {"role": "user", "content": "recent user correction: fix the bug"},
        {"role": "assistant", "content": "final target assistant response"},
    ]
    fitted = mod.fit_messages_tail(msgs, max_chars=1200)
    assert fitted is not None
    assert fitted[0]["role"] == "system"
    assert fitted[0]["content"].startswith("[harness=omp]")
    assert fitted[-1] == {"role": "assistant", "content": "final target assistant response"}
    assert fitted[-2] == {"role": "user", "content": "recent user correction: fix the bug"}
    total_chars = sum(len(m["content"]) for m in fitted)
    assert total_chars <= 1200


def test_fit_messages_tail_rejects_empty_or_non_assistant_end() -> None:
    mod = _load_script("export_peft_and_train_data.py")
    assert mod.fit_messages_tail([{"role": "user", "content": "hi"}], max_chars=1000) is None
    assert (
        mod.fit_messages_tail(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "   "}],
            max_chars=1000,
        )
        is None
    )


def test_peft_mlx_roundtrip_exact_keys_and_shapes(tmp_path: Path) -> None:
    mod = _load_script("export_peft_and_train_data.py")
    peft_in = tmp_path / "peft_in"
    mlx_mid = tmp_path / "mlx_mid"
    peft_out = tmp_path / "peft_out"
    peft_in.mkdir()

    rng = np.random.default_rng(7)
    a_mat = rng.standard_normal((32, 2048)).astype(np.float32)
    b_mat = rng.standard_normal((1024, 32)).astype(np.float32)
    orig_tensors = {
        "base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_A.weight": a_mat,
        "base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_B.weight": b_mat,
    }
    save_file(orig_tensors, str(peft_in / "adapter_model.safetensors"))
    (peft_in / "adapter_config.json").write_text(
        json.dumps({"r": 32, "lora_alpha": 64, "lora_dropout": 0.0, "target_modules": ["q_proj"]}),
        encoding="utf-8",
    )

    mlx_cfg = mod.convert_peft_to_mlx(peft_in, mlx_mid)
    assert mlx_cfg["lora_parameters"]["rank"] == 32
    assert mlx_cfg["lora_parameters"]["scale"] == 2.0
    assert mlx_cfg["lora_parameters"]["keys"] == ["self_attn.q_proj"]
    mlx_tensors = load_file(str(mlx_mid / "adapters.safetensors"))
    assert mlx_tensors["model.layers.11.self_attn.q_proj.lora_a"].shape == (2048, 32)
    assert mlx_tensors["model.layers.11.self_attn.q_proj.lora_b"].shape == (32, 1024)

    peft_cfg = mod.convert_mlx_to_peft(mlx_mid, peft_out, base_model="Qwen/Qwen4-35B-A3B", rank=32, alpha=64.0)
    assert peft_cfg["r"] == 32
    assert peft_cfg["lora_alpha"] == 64.0
    assert peft_cfg["base_model_name_or_path"] == "Qwen/Qwen4-35B-A3B"
    rt_tensors = load_file(str(peft_out / "adapter_model.safetensors"))
    assert set(rt_tensors.keys()) == set(orig_tensors.keys())
    for k in orig_tensors:
        np.testing.assert_allclose(rt_tensors[k], orig_tensors[k])


def test_sync_from_agent_corpus_idempotent_and_redacts(tmp_path: Path) -> None:
    mod = _load_script("sync_from_agent_corpus.py")
    delta = tmp_path / "delta.jsonl"
    store_dir = tmp_path / "songe-data"
    state_file = tmp_path / "watermark.json"

    rec = {
        "schema": "agent_corpus.openai_exchange/v1",
        "import_key": "k-test-1",
        "watermark_id": 1001,
        "timestamp": 1794133646.0,
        "request": {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "my token is ghp_abcdefghijklmnopqrstuvwxyz1234567890"}],
            "metadata": {"songe_import": {"key": "k-test-1", "source": "omp", "session_id": "s1"}},
        },
        "response": {
            "id": "imp_k1",
            "object": "chat.completion",
            "created": 1794133646,
            "model": "qwen4-35b-a3b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        },
    }
    delta.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    s1 = mod.ingest_openai_delta(delta, store_dir, state_file=state_file)
    assert s1["recorded"] == 1
    assert s1["skipped_duplicate"] == 0
    assert s1["watermark_after"] == 1001
    assert s1["redactions"] >= 1
    assert json.loads(state_file.read_text(encoding="utf-8"))["watermark"] == 1001

    # Idempotent re-run records 0 duplicates
    s2 = mod.ingest_openai_delta(delta, store_dir, state_file=state_file)
    assert s2["recorded"] == 0
    assert s2["skipped_duplicate"] == 1
