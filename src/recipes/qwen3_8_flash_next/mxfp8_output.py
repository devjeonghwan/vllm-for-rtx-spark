"""Small-batch W8A16 Marlin on the text attention output projection."""

import logging


_SHAPE = (2560, 6144)
_ROWS = (4, 7, 8)
_log = logging.getLogger("vllm.rtx_spark")


def output_layers(language, original_type):
    """Only select language-model attention outputs from the original B12x provider."""
    for block in language.model.layers:
        attention = getattr(block, "linear_attn", None)
        if attention is not None:
            layer = attention.out_proj
        else:
            layer = block.self_attn.o_proj
        method = getattr(layer, "quant_method", None)
        if type(getattr(method, "kernel", None)) is not original_type:
            continue
        if (layer.output_size_per_partition, layer.input_size_per_partition) != _SHAPE:
            continue
        if getattr(layer, "bias", None) is not None or getattr(layer, "is_bmm", False):
            continue
        yield layer


def use_marlin(x, bias, torch):
    return (not torch.compiler.is_compiling() and bias is None
            and isinstance(x, torch.Tensor) and x.ndim == 2
            and x.is_cuda and x.dtype == torch.bfloat16 and x.shape[1] == _SHAPE[1]
            and x.shape[0] in _ROWS)


def install(model, config):
    import torch
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        apply_mxfp8_marlin_linear, prepare_mxfp8_layer_for_marlin,
    )

    overrides = config.kernel_config.linear_backend_per_quant or {}
    backend = overrides.get("mxfp8", config.kernel_config.linear_backend)
    if backend not in ("auto", "b12x"):
        _log.info("Keeping configured MXFP8 linear backend %s", backend)
        return
    language = model.get_language_model() if hasattr(model, "get_language_model") else model
    parallel = config.parallel_config
    if (type(language).__name__ != "Qwen4ExpForCausalLM" or len(language.model.layers) != 48
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or config.lora_config is not None):
        raise ValueError("target_mxfp8_marlin_out requires the 48-layer Qwen text model, TP1, PP1 and no LoRA")

    def pack(layer):
        raw = layer.b12x_mxfp8_packed_weight.weight
        weights, scales = raw.values, raw.scale_rows
        n, k = _SHAPE
        if (tuple(weights.shape) != _SHAPE or tuple(scales.shape) != (1, n, k // 32)
                or weights.dtype != torch.float8_e4m3fn or not weights.is_cuda
                or scales.device != weights.device or scales.dtype not in (torch.float8_e8m0fnu, torch.uint8)):
            raise ValueError("Expected original Qwen E4M3 weights and compact E8M0 block-32 scales")
        # The Marlin packer replaces the holder's Parameters. B12x retains its own storage.
        holder = torch.nn.Module()
        holder.output_size_per_partition, holder.input_size_per_partition = n, k
        holder.weight = torch.nn.Parameter(weights, requires_grad=False)
        holder.weight_scale = torch.nn.Parameter(scales.view(torch.uint8).reshape(n, k // 32), requires_grad=False)
        prepare_mxfp8_layer_for_marlin(holder)
        size = 0
        for name, value in (("_rtx_out_weight", holder.weight), ("_rtx_out_scale", holder.weight_scale)):
            current = getattr(layer, name, None)
            if current is None:
                layer.register_buffer(name, value.detach(), persistent=False)
            else:
                current.copy_(value.detach())
            size += value.numel() * value.element_size()
        return size

    class OutputKernel(B12xMxfp8LinearKernel):
        def process_weights_after_loading(self, layer):
            super().process_weights_after_loading(layer)
            pack(layer)

        def apply_weights(self, layer, x, bias=None):
            if use_marlin(x, bias, torch):
                return apply_mxfp8_marlin_linear(x, layer._rtx_out_weight, layer._rtx_out_scale,
                                                 None, _SHAPE[0], _SHAPE[1])
            return super().apply_weights(layer, x, bias)

    count, size = 0, 0
    for layer in output_layers(language, B12xMxfp8LinearKernel):
        kernel = OutputKernel(layer.quant_method.kernel.config)
        size += pack(layer)
        layer.quant_method.kernel = kernel
        layer._rtx_static_weight_projection = "target_mxfp8_marlin_out"
        count += 1
    _log.info("Installed selective MXFP8 Marlin on %d Qwen text attention outputs, rows=%s, extra packed bytes=%d",
              count, _ROWS, size)
