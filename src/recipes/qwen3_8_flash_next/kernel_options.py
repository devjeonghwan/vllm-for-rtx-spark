"""Qwen small-row kernel choices and their vLLM startup requirements."""

import os

from ...optimizations import Option


OPTIONS = (
    Option("target_attention_projections", dict),
    Option("moe_verify_backend", str),
    Option("hc_down_silu_tile", int),
    # Normalize legacy YAML keys before passing options to workers.
    Option("target_nvfp4_attn_in", bool),
    Option("target_mxfp8_marlin_out", bool),
    Option("humming_attention", bool),
    Option("csf_moe_verify", bool),
    Option("hc_down_silu_tile16", bool),
)


def _projections(options):
    old_input = options.pop("target_nvfp4_attn_in", None)
    old_output = options.pop("target_mxfp8_marlin_out", None)
    old_humming = options.pop("humming_attention", None)
    requested = options.get("target_attention_projections")
    if old_input is not None or old_output is not None or old_humming is not None:
        if requested is not None:
            raise ValueError("target_attention_projections cannot be combined with "
                             "target_nvfp4_attn_in, target_mxfp8_marlin_out or humming_attention")
        requested = {}
        if old_input:
            requested["input"] = "nvfp4"
        if old_output:
            requested["output"] = "mxfp8"
        if old_humming:
            requested["backend"] = "humming"
        if not requested:
            return
    if requested is None:
        return
    if requested.keys() - {"input", "output", "backend"}:
        raise ValueError("target_attention_projections accepts only input, output and backend")
    if not ("input" in requested or "output" in requested):
        raise ValueError("target_attention_projections requires input or output")
    if "input" in requested and requested["input"] != "nvfp4":
        raise ValueError("target_attention_projections.input must be nvfp4")
    if "output" in requested and requested["output"] != "mxfp8":
        raise ValueError("target_attention_projections.output must be mxfp8")
    backend = requested.get("backend", "marlin")
    if backend not in ("marlin", "humming"):
        raise ValueError("target_attention_projections.backend must be marlin or humming")
    options["target_attention_projections"] = dict(requested, backend=backend)


def _field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _backend(config, key):
    # --linear-backend and --moe-backend override KernelConfig on EngineArgs.
    override = getattr(config, key, "auto")
    if override != "auto":
        return override
    return _field(getattr(config, "kernel_config", None), key, "auto")


def normalize_options(config, resolved):
    options = dict(resolved)
    _projections(options)
    for old, new, base, enabled in (("csf_moe_verify", "moe_verify_backend", "inherit", "csf"),
                                   ("hc_down_silu_tile16", "hc_down_silu_tile", 8, 16)):
        if old in options:
            if new in options:
                raise ValueError(f"{old} cannot be combined with {new}")
            options[new] = enabled if options.pop(old) else base
        else:
            options.setdefault(new, base)
    projections = options.get("target_attention_projections", {})
    moe = options["moe_verify_backend"]
    tile = options["hc_down_silu_tile"]
    if moe not in ("inherit", "csf"):
        raise ValueError("moe_verify_backend must be inherit or csf")
    if tile not in (8, 16):
        raise ValueError("hc_down_silu_tile must be 8 or 16")
    if options.get("dual_draft_cache") and "input" not in projections:
        raise ValueError("dual_draft_cache requires target_attention_projections.input: nvfp4")
    if config is None or (not projections and moe == "inherit" and tile == 8):
        return options

    if projections:
        load = getattr(config, "load_config", config)
        if _field(load, "load_format", "auto") != "mbx":
            raise ValueError("target_attention_projections requires load-format: mbx")
        kernel = getattr(config, "kernel_config", None)
        overrides = _field(kernel, "linear_backend_per_quant") or {}
        if overrides.get("mxfp8", _backend(config, "linear_backend")) not in ("auto", "b12x"):
            raise ValueError("target_attention_projections requires the b12x or auto MXFP8 linear backend")
        parallel = getattr(config, "parallel_config", config)
        if any(_field(parallel, key, 1) != 1 for key in ("tensor_parallel_size", "pipeline_parallel_size")):
            raise ValueError("target_attention_projections requires TP1 and PP1")
        if getattr(config, "enable_lora", False) or getattr(config, "lora_config", None) is not None:
            raise ValueError("target_attention_projections is incompatible with LoRA")
    if moe == "csf" and _backend(config, "moe_backend") not in ("auto", "marlin"):
        raise ValueError("moe_verify_backend: csf requires the marlin or auto MoE backend")
    if tile == 16 and int(os.environ.get("VLLM_BATCH_INVARIANT", "0")):
        raise ValueError("hc_down_silu_tile: 16 is incompatible with VLLM_BATCH_INVARIANT")

    model = getattr(config, "model_config", config)
    dtype = _field(model, "dtype")
    if dtype is not None and str(dtype) not in ("auto", "bfloat16", "torch.bfloat16"):
        raise ValueError("Qwen small-row projection, CSF verification and HC kernels require bfloat16")
    hf = _field(model, "hf_config")
    text = _field(model, "hf_text_config") or _field(hf, "text_config", hf)
    if text is not None:
        dimensions = {"hidden_size": 2560}
        if projections:
            dimensions["num_hidden_layers"] = 48
        if moe == "csf":
            dimensions.update(num_experts=512, num_experts_per_tok=10)
        if tile == 16:
            dimensions.update(hc_count=4, hc_lowrank=320)
        for field, expected in dimensions.items():
            actual = _field(text, field)
            if actual is not None and actual != expected:
                raise ValueError(f"Selected Qwen kernels require {field}={expected}, got {actual}")
    scheduler = getattr(config, "scheduler_config", config)
    max_rows = _field(scheduler, "max_num_batched_tokens")
    if max_rows is not None:
        output_min_rows = 1 if projections.get("backend") == "humming" else 4
        for name, needed in (("target_attention_projections.input", 2 if "input" in projections else 0),
                             ("target_attention_projections.output", output_min_rows if "output" in projections else 0),
                             ("hc_down_silu_tile: 16", 8 if tile == 16 else 0)):
            if needed and max_rows < needed:
                raise ValueError(f"{name} requires max-num-batched-tokens >= {needed}")
    return options
