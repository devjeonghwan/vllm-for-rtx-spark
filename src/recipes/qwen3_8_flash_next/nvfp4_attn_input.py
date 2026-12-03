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
        if type(getattr(getattr(layer, "quant_method", None), "kernel", None)) is not original_type:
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


def install(model, config):
    import torch
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import apply_fp4_marlin_linear
    from vllm._rtx_spark.recipes.qwen3_8_flash_next import dflash_nvfp4_core

    overrides = config.kernel_config.linear_backend_per_quant or {}
    backend = overrides.get("mxfp8", config.kernel_config.linear_backend)
    if backend not in ("auto", "b12x"):
        _log.info("Keeping configured MXFP8 backend %s", backend)
        return
    language = model.get_language_model() if hasattr(model, "get_language_model") else model
    parallel = config.parallel_config
    if (type(language).__name__ != "Qwen4ExpForCausalLM" or len(language.model.layers) != 48
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or config.lora_config is not None):
        raise ValueError("target_nvfp4_attn_in requires the 48-layer Qwen target, TP1, PP1 and no LoRA")

    def pack(layer):
        with torch.inference_mode():
            holder = dflash_nvfp4_core.make(SimpleNamespace(weight=unpack(layer, torch)), chunk_rows=1024)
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
                return apply_fp4_marlin_linear(
                    dflash_nvfp4_core.marlin_input(x), layer._rtx_attn_in_weight, layer._rtx_attn_in_weight_scale,
                    layer._rtx_attn_in_weight_global_scale, None, layer.output_size_per_partition,
                    layer.input_size_per_partition,
                )
            return super().apply_weights(layer, x, bias)

    count, size = 0, 0
    for layer in layers(language, B12xMxfp8LinearKernel):
        size += pack(layer)
        layer.quant_method.kernel = InputKernel(layer.quant_method.kernel.config)
        layer._rtx_static_weight_projection = "target_nvfp4_attn_in"
        count += 1
    _log.info("Installed NVFP4 Marlin on %d Qwen target attention inputs, rows=%s, extra packed bytes=%d",
              count, _ROWS, size)
