"""Weight-only NVFP4 for small Qwen target attention input projections."""
import logging
from types import SimpleNamespace


_ROWS = (2, 4, 7, 8)
_log = logging.getLogger("vllm.rtx_spark")


def layers(language, original_type):
    for block in language.model.layers:
        attention = getattr(block, "linear_attn", None)
        if attention is None:
            layer, width = block.self_attn.qkv_proj, 13952
        else:
            layer, width = attention.in_proj_qkvz, 16384
        method = getattr(layer, "quant_method", None)
        if (type(getattr(method, "kernel", None)) is not original_type
                and getattr(layer, "_rtx_static_weight_projection", None) != "target_attention_projections.input"):
            continue
        if (layer.output_size_per_partition, layer.input_size_per_partition) != (width, 2560):
            continue
        if getattr(layer, "bias", None) is None and not getattr(layer, "is_bmm", False):
            yield layer


def use_nvfp4(x, bias, torch):
    return (not torch.compiler.is_compiling() and bias is None
            and isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_cuda
            and x.dtype == torch.bfloat16 and x.shape[1] == 2560 and x.shape[0] in _ROWS)


def unpack(layer, torch, chunk_rows=1024):
    raw = layer.b12x_mxfp8_packed_weight.weight
    values, scales = raw.values, raw.scale_rows
    n, k = layer.output_size_per_partition, layer.input_size_per_partition
    if (tuple(values.shape) != (n, k) or tuple(scales.shape) != (1, n, k // 32)
            or values.dtype != torch.float8_e4m3fn or not values.is_cuda
            or scales.device != values.device or scales.dtype not in (torch.float8_e8m0fnu, torch.uint8)):
        raise ValueError("Expected Qwen MXFP8 E4M3 values and compact E8M0 block-32 scales")
    scales = scales.view(torch.float8_e8m0fnu).reshape(n, k // 32)
    result = torch.empty((n, k), dtype=torch.bfloat16, device=values.device)
    for first in range(0, n, chunk_rows):
        last = min(first + chunk_rows, n)
        blocks = values[first:last].float().reshape(last - first, k // 32, 32)
        blocks.mul_(scales[first:last].float().unsqueeze(-1))
        result[first:last].copy_(blocks.view(last - first, k))
    return result


def install(model, config, backend="marlin"):
    import torch
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import apply_fp4_marlin_linear
    from vllm._rtx_spark.recipes.qwen3_8_flash_next import dflash_nvfp4_core

    overrides = config.kernel_config.linear_backend_per_quant or {}
    base_backend = overrides.get("mxfp8", config.kernel_config.linear_backend)
    if base_backend not in ("auto", "b12x"):
        raise ValueError(f"target_attention_projections.input requires B12x MXFP8 weights, got {base_backend}")
    language = model.get_language_model() if hasattr(model, "get_language_model") else model
    parallel = config.parallel_config
    if (type(language).__name__ != "Qwen4ExpForCausalLM" or len(language.model.layers) != 48
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or config.lora_config is not None):
        raise ValueError("target_attention_projections.input requires the 48-layer Qwen target, TP1, PP1 and no LoRA")

    humming = None
    if backend == "humming":
        from . import humming_attention as humming

    def pack(layer):
        with torch.inference_mode():
            original = unpack(layer, torch)
            if humming is not None:
                from .helpers.mbx_draft_head2 import _quant_nvfp4
                weights, scales, scale = dflash_nvfp4_core.quantize_weight(original, _quant_nvfp4, chunk_rows=1024)
                return humming.pack(layer, weights, scales, scale)
            holder = dflash_nvfp4_core.make(SimpleNamespace(weight=original), chunk_rows=1024)
            size = 0
            for suffix in ("weight", "weight_scale", "weight_global_scale"):
                name = "_rtx_attn_in_" + suffix
                value = getattr(holder, suffix).detach()
                current = getattr(layer, name, None)
                if current is None:
                    layer.register_buffer(name, value, persistent=False)
                else:
                    current.copy_(value)
                size += value.numel() * value.element_size()
            return size

    class InputKernel(B12xMxfp8LinearKernel):
        def process_weights_after_loading(self, layer):
            super().process_weights_after_loading(layer)
            pack(layer)

        def apply_weights(self, layer, x, bias=None):
            if use_nvfp4(x, bias, torch):
                if humming is not None:
                    return humming.apply(layer, x)
                return apply_fp4_marlin_linear(
                    dflash_nvfp4_core.marlin_input(x), layer._rtx_attn_in_weight, layer._rtx_attn_in_weight_scale,
                    layer._rtx_attn_in_weight_global_scale, None, layer.output_size_per_partition,
                    layer.input_size_per_partition,
                )
            return super().apply_weights(layer, x, bias)

    selected = list(layers(language, B12xMxfp8LinearKernel))
    if not selected:
        raise ValueError("target_attention_projections.input did not match any eligible Qwen layers")
    size = 0
    for layer in selected:
        if getattr(layer, "_rtx_static_weight_projection", None) == "target_attention_projections.input":
            if hasattr(layer, "_rtx_humming_config") != (humming is not None):
                raise ValueError("Restart to change the target attention projection backend")
            continue
        size += pack(layer)
        layer.quant_method.kernel = InputKernel(layer.quant_method.kernel.config)
        layer._rtx_static_weight_projection = "target_attention_projections.input"
    _log.info("Installed small-row NVFP4 on %d Qwen attention inputs with %s, rows=%s, extra packed bytes=%d",
              len(selected), backend, _ROWS, size)
