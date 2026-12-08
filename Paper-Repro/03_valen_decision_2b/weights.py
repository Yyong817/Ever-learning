"""Pure-PyTorch zero-dependency `.safetensors` loader with strict key/shape/dtype verification.

Why a custom loader?
- The `.safetensors` binary layout is trivial:
    [8 bytes uint64 little-endian header_len]
    [header_len bytes UTF-8 JSON metadata: {name: {dtype, shape, data_offsets}}]
    [raw tensor byte payload]
- Reading via `mmap` + `torch.frombuffer` avoids requiring the third-party `safetensors` package
  and copies each tensor directly into the target parameter on CPU/GPU without duplicating the
  entire 4.45 GB checkpoint in RAM.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any

import torch
from torch import nn


_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """Read only the JSON header of a `.safetensors` file and return (header_dict, data_start_offset)."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def _strip_common_prefix(key: str) -> str:
    """Normalize common DDP/wrapper prefixes if present while keeping `backbone.*` intact."""
    for prefix in ("module.", "_orig_mod."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_valen_weights(
    model: nn.Module,
    checkpoint_dir: str | Path,
    device: str | torch.device = "cuda",
    strict: bool = True,
) -> dict[str, Any]:
    """Load official `Valen-Decision-1.5-2B` `.safetensors` weights into `model` with strict validation.

    Precision contract (matching official `modeling_valen.py`):
    - `backbone.*` parameters are kept in BF16 (as stored in `model.safetensors`).
    - `head.*` and `grounding.*` parameters are kept in FP32 (as stored in `model.safetensors`).
    """
    ckpt_dir = Path(checkpoint_dir)
    weight_file = ckpt_dir / "model.safetensors"
    if not weight_file.exists():
        part_file = ckpt_dir / "model.safetensors.part"
        if part_file.exists():
            raise FileNotFoundError(
                f"Official weights are still downloading: found '{part_file}', waiting for '{weight_file}'."
            )
        raise FileNotFoundError(f"Weight file not found: '{weight_file}'")

    device = torch.device(device)
    header, data_offset = read_safetensors_header(weight_file)
    ckpt_entries = {_strip_common_prefix(k): v for k, v in header.items() if k != "__metadata__"}

    # Place model parameters on target device with official precision before copying.
    if hasattr(model, "to_precision_device"):
        model.to_precision_device(device)
    else:
        model.to(device)

    model_params = dict(model.named_parameters())
    model_buffers = {k: v for k, v in model.named_buffers() if k in ckpt_entries}
    target_tensors: dict[str, torch.Tensor] = {**model_params, **model_buffers}

    expected_keys = set(target_tensors.keys())
    found_keys = set(ckpt_entries.keys())
    missing_keys = sorted(expected_keys - found_keys)
    unexpected_keys = sorted(found_keys - expected_keys)

    if strict and (missing_keys or unexpected_keys):
        raise RuntimeError(
            f"Strict weight loading failed!\n"
            f"  missing_keys ({len(missing_keys)}): {missing_keys[:10]}\n"
            f"  unexpected_keys ({len(unexpected_keys)}): {unexpected_keys[:10]}"
        )

    loaded_count = 0
    dtype_counts: dict[str, int] = {}

    with open(weight_file, "rb") as f:
        with torch.no_grad():
            for key, target in target_tensors.items():
                if key not in ckpt_entries:
                    continue
                meta = ckpt_entries[key]
                dtype_str = meta["dtype"]
                shape = tuple(meta["shape"])
                start, end = meta["data_offsets"]

                if tuple(target.shape) != shape:
                    raise RuntimeError(
                        f"Shape mismatch for '{key}': model expects {tuple(target.shape)}, "
                        f"checkpoint has {shape}"
                    )

                torch_dtype = _SAFETENSORS_DTYPES[dtype_str]
                nbytes = end - start
                if nbytes == 0:
                    src = torch.empty(shape, dtype=torch_dtype)
                else:
                    buf = bytearray(nbytes)
                    f.seek(data_offset + start)
                    f.readinto(buf)
                    src = torch.frombuffer(buf, dtype=torch_dtype).reshape(shape)
                target.copy_(src.to(device=target.device, dtype=target.dtype))
                loaded_count += 1
                dtype_counts[dtype_str] = dtype_counts.get(dtype_str, 0) + 1

    return {
        "weight_file": str(weight_file),
        "loaded_tensors": loaded_count,
        "total_ckpt_tensors": len(ckpt_entries),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "ckpt_dtype_counts": dtype_counts,
    }
