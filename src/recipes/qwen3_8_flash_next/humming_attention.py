"""Small-row W4A16 and W8A16 attention on Windows ARM64 SM121."""
from functools import cache
from hashlib import sha256
import json
import platform
import sys

import torch

from ...runtime import resources_root

_ASSETS = resources_root() / "native" / "humming"
_GEOMETRIES = {(2560, 6144): ("out8", 8), (13952, 2560): ("in4regular", 4),
               (16384, 2560): ("in4linear", 4)}
_FILES = {"out8.cubin", "out8_m16.cubin", "in4linear.cubin", "in4regular.cubin", "repack8.cubin",
          "repack4.cubin", "vllm_spark_humming.dll"}


@cache
def _operators(device):
    if sys.platform != "win32" or platform.machine().lower() not in ("arm64", "aarch64") or getattr(device, "type", None) != "cuda":
        raise ValueError("Humming attention projections require Windows ARM64 and a CUDA device")
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor, props.multi_processor_count) != (12, 1, 48):
        raise ValueError("Humming attention projections require an SM121 device with 48 multiprocessors")
    try:
        manifest = json.loads((_ASSETS / "manifest.json").read_bytes())
        if set(manifest) != _FILES:
            raise ValueError("incomplete Humming artifact manifest")
        for name, expected in manifest.items():
            if sha256((_ASSETS / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"invalid Humming artifact {name}")
        torch.ops.load_library(str(_ASSETS / "vllm_spark_humming.dll"))
        ops = torch.ops.vllm_spark_humming
        configs = {}
        kinds = {kind for kind, _ in _GEOMETRIES.values()} | {"out8_m16"}
        for kind in sorted(kinds):
            kernel_id, _ = ops.register_kernel(str(_ASSETS / (kind + ".cubin")))
            configs[kind] = torch.tensor([0, 1 << 30, kernel_id, 0], dtype=torch.int64, device="cpu")
        return ops, configs
    except (OSError, ValueError, RuntimeError, AttributeError) as exc:
        raise RuntimeError(f"Cannot initialize the selected Humming projection backend: {exc}") from exc


def group_scales(scales):
    # Humming transform_humming_weight_scale, non-PPU group scales, N64 layout.
    groups, channels = scales.shape[1], scales.shape[0]
    transposed = scales.view(torch.uint8).t().contiguous()
    return transposed.reshape(-1, 8, 8).transpose(1, 2).contiguous().reshape(groups, channels).view(scales.dtype)


def pack(layer, weights, scales, global_scale=None):
    """Prepare one selected small-row layout. Parameter reloads reuse the original buffer addresses."""
    n, k = layer.output_size_per_partition, layer.input_size_per_partition
    kind, bits = _GEOMETRIES[n, k]
    op, configs = _operators(weights.device)
    scale_dtype = torch.float8_e4m3fn if bits == 4 else torch.float8_e8m0fnu
    expected = torch.uint8 if bits == 4 else torch.float8_e4m3fn
    group_size = 16 if bits == 4 else 32
    if (weights.dtype != expected or weights.shape != (n, k * bits // 8)
            or scales.dtype not in (scale_dtype, torch.uint8) or scales.shape != (n, k // group_size)
            or scales.device != weights.device or (global_scale is not None) != (bits == 4)):
        raise ValueError("unexpected Qwen Humming weight layout")
    pack_path = str(_ASSETS / f"repack{bits}.cubin")
    packed = op.repack(weights.contiguous().view(torch.int32), bits, pack_path)
    buffers = dict(weight=packed, scale=group_scales(scales.view(scale_dtype)))
    if bits == 4:
        buffers["global_scale"] = torch.full((1,), global_scale, dtype=torch.float32, device=weights.device)
    is_reload = hasattr(layer, "_rtx_humming_config")
    if not is_reload:
        buffers["locks"] = torch.zeros((2048,), dtype=torch.int32, device=weights.device)
    for name, value in buffers.items():
        name = "_rtx_humming_" + name
        if is_reload:
            getattr(layer, name).copy_(value)
        else:
            layer.register_buffer(name, value.detach(), persistent=False)
    layer._rtx_humming_config = configs[kind]
    if kind == "out8":
        layer._rtx_humming_m16_config = configs["out8_m16"]
    layer._rtx_humming_op = op.launch_kernel.default
    return sum(buf.numel() * buf.element_size() for key, buf in layer.named_buffers(recurse=False)
               if key.startswith("_rtx_humming_"))


def apply(layer, x, *, config=None):
    # The Humming ABI requires contiguous, 16-byte-aligned activation storage.
    if not x.is_contiguous():
        x = x.contiguous()
    elif x.storage_offset() % 8:
        x = x.clone(memory_format=torch.contiguous_format)
    return layer._rtx_humming_op(
        layer._rtx_humming_config if config is None else config, x, layer._rtx_humming_weight, layer._rtx_humming_scale,
        getattr(layer, "_rtx_humming_global_scale", None),
        None, None, None, None, None, None, None, None, None, layer._rtx_humming_locks, 1, 0,
    )
