"""Optional W8A16 Marlin projections for one DFlash2 query block."""

import logging


_LAYERS = (
    ("self_attn", "qkv_proj", (6144, 2560)),
    ("self_attn", "o_proj", (2560, 4096)),
    ("mlp", "gate_up_proj", (15360, 2560)),
    ("mlp", "down_proj", (2560, 7680)),
)


def draft_layers(draft, target):
    """Select the decoder's five repeated blocks and reject any shared weights."""
    if type(draft).__name__ != "DFlash2Qwen3ForCausalLM" or len(draft.model.layers) != 5:
        raise ValueError("dflash2_fp8_linears requires the five-layer Qwen DFlash2 model")
    target_modules = {id(m) for m in target.modules()}
    target_storages = {p.untyped_storage().data_ptr() for p in target.parameters()}
    chosen = []
    for block in draft.model.layers:
        for parent_name, child_name, shape in _LAYERS:
            layer = getattr(getattr(block, parent_name), child_name)
            weight = layer.weight
            if id(layer) in target_modules or weight.untyped_storage().data_ptr() in target_storages:
                raise ValueError("A DFlash2 projection is shared with the target")
            if (getattr(layer, "bias", None) is not None or tuple(weight.shape) != shape
                    or str(weight.dtype) != "torch.bfloat16" or not weight.is_cuda
                    or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"):
                raise ValueError(f"Unsupported DFlash2 {child_name} weight or method")
            chosen.append(layer)
    return chosen


def install(config, draft, target, *, batched=False):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from .draft_fp8_projection import build_projection

    if getattr(draft, "_rtx_fp8_query_installed", False):
        return
    parallel = config.parallel_config
    if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
        raise ValueError("dflash2_fp8_linears requires TP1 and PP1")
    if getattr(draft.model, "_fused_kv_weight", None) is None:
        raise ValueError("dflash2_fp8_linears requires the original fused BF16 context KV weights")
    layers = draft_layers(draft, target)
    query_rows = range(2, 65) if batched else (8,)

    class DraftQueryMethod(UnquantizedLinearMethod):
        def __init__(self, original):
            self.original = original

        def apply(self, layer, x, bias=None):
            if x.ndim == 2 and x.shape[0] in query_rows and bias is None:
                return layer._rtx_query_fp8(x)
            return self.original.apply(layer, x, bias)

        def process_weights_after_loading(self, layer):
            self.original.process_weights_after_loading(layer)
            layer._rtx_query_fp8 = build_projection(layer.weight)

    packed = [build_projection(layer.weight) for layer in layers]
    for layer, projection in zip(layers, packed, strict=True):
        layer._rtx_query_fp8 = projection
        layer.quant_method = DraftQueryMethod(layer.quant_method)
        layer._rtx_static_weight_projection = "dflash2_fp8_linears"
    draft._rtx_fp8_query_installed = True
    logging.getLogger("vllm.rtx_spark").info(
        "DFlash2 W8A16 query projections installed for %d linears at %s rows; context KV uses BF16",
        len(layers), "2-64" if batched else "8",
    )
