"""Offline frozen GPT-2 semantic anchor lookup table builder.

Precomputes a [N, 1875, 768] float16 lookup table (5 x 5 x 5 x 3 x 5 quantized
regime descriptors per variable) so online training & inference incur ZERO LLM latency.
"""
from __future__ import annotations

import itertools
import os
import tempfile
from pathlib import Path
from typing import Iterator, Union

import torch

LEVELS = ("very low", "low", "normal", "high", "very high")
TRENDS = ("decreasing", "stable", "increasing")
STATE_COUNT = len(LEVELS) ** 4 * len(TRENDS)  # 1875
GPT2_WIDTH = 768
CACHE_VERSION = 1


def semantic_prompts(variable_number: int) -> Iterator[str]:
    """Yield all 1,875 prompts for a 1-based variable index in semantic_codes order."""
    if variable_number < 1:
        raise ValueError("variable numbers start at 1")
    for level, fluctuation, value_range, trend, variation in itertools.product(
        LEVELS, LEVELS, LEVELS, TRENDS, LEVELS
    ):
        yield (
            f"Variable {variable_number} shows a {level} operating level, "
            f"{fluctuation} fluctuation intensity, {value_range} value range, "
            f"{trend} temporal trend, and {variation} local variation "
            "relative to its normal reference state."
        )


def _model_signature(gpt2_source: Union[str, Path]) -> dict:
    p = Path(gpt2_source)
    if p.is_dir():
        files = [
            (f.name, f.stat().st_size, f.stat().st_mtime_ns)
            for f in sorted(p.iterdir())
            if f.is_file() and f.suffix in {".bin", ".safetensors", ".json", ".txt", ".model"}
        ]
        return {"path": str(p.resolve()), "files": files}
    return {"hub_id": str(gpt2_source)}


def build_semantic_table(
    gpt2_source: Union[str, Path],
    cache_path: Union[str, Path],
    n_vars: int = 55,
    device: Union[str, torch.device] = "cuda",
    batch_size: int = 128,
) -> torch.Tensor:
    """Build or load a cached CPU float16 [n_vars, 1875, 768] GPT-2 semantic anchor table."""
    if n_vars < 1 or batch_size < 1:
        raise ValueError("n_vars and batch_size must be positive")
    cache_path = Path(cache_path)
    device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    local_only = Path(gpt2_source).is_dir()
    signature = _model_signature(gpt2_source)

    table = None
    if cache_path.is_file():
        saved = torch.load(cache_path, map_location="cpu", weights_only=True)
        existing = saved.get("table") if isinstance(saved, dict) else None
        if (
            torch.is_tensor(existing)
            and existing.ndim == 3
            and existing.shape[1:] == (STATE_COUNT, GPT2_WIDTH)
            and existing.dtype == torch.float16
        ):
            if existing.shape[0] >= n_vars:
                return existing[:n_vars]
            table = existing

    from transformers import AutoModel, AutoTokenizer

    first_var = 0 if table is None else table.shape[0]
    full_table = torch.empty(n_vars, STATE_COUNT, GPT2_WIDTH, dtype=torch.float16, device="cpu")
    if table is not None:
        full_table[:first_var].copy_(table)

    tokenizer = AutoTokenizer.from_pretrained(str(gpt2_source), local_files_only=local_only)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    infer_dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(str(gpt2_source), local_files_only=local_only)
    if model.config.hidden_size != GPT2_WIDTH:
        raise ValueError(f"expected GPT-2 hidden size {GPT2_WIDTH}, got {model.config.hidden_size}")
    model.to(device=device, dtype=infer_dtype).eval().requires_grad_(False)

    with torch.inference_mode():
        for var_idx in range(first_var, n_vars):
            prompts = list(semantic_prompts(var_idx + 1))
            for start in range(0, STATE_COUNT, batch_size):
                batch = prompts[start : start + batch_size]
                encoded = tokenizer(
                    batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
                ).to(device)
                hidden = model(**encoded, use_cache=False).last_hidden_state
                last_token = encoded["attention_mask"].sum(dim=1) - 1
                vectors = hidden[torch.arange(len(batch), device=device), last_token]
                full_table[var_idx, start : start + len(batch)].copy_(vectors)
            if (var_idx + 1) % 5 == 0 or var_idx + 1 == n_vars:
                print(f"Encoded frozen GPT-2 semantic anchors: {var_idx + 1}/{n_vars}", flush=True)

    if not torch.isfinite(full_table).all():
        raise ValueError("Non-finite GPT-2 embeddings produced; cache not saved.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        torch.save({"version": CACHE_VERSION, "model": signature, "table": full_table}, temp_path)
        os.replace(temp_path, cache_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return full_table
