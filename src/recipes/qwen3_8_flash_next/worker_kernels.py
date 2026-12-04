"""Check explicitly selected kernels against the loaded target and its CUDA device."""


def validate_loaded_kernels(model, device, options):
    if options.get("moe_verify_backend") == "csf":
        from ...kernels.csf import verify_moe

        if not any(verify_moe.supported_experts(layer, device) for layer in model.modules()):
            raise ValueError("moe_verify_backend=csf requires target Marlin experts with NVFP4 CSF scales")
        if verify_moe.bind((8, 4), device) is None:
            raise ValueError("moe_verify_backend=csf requires both native CSF verification kernels on SM121")

    if options.get("hc_down_silu_tile") == 16:
        import torch
        from vllm import envs
        from ...kernels.cute import hc_aot

        if (envs.VLLM_BATCH_INVARIANT or not hc_aot.available()
                or torch.cuda.get_device_capability(device) != (12, 1)):
            raise ValueError("hc_down_silu_tile=16 requires Windows SM121 HC AOT and batch invariance disabled")
        for layer in model.modules():
            if getattr(layer, "_use_hc_down_silu", False) and getattr(layer, "_hc_down_silu_tile16", False):
                hc_aot.get_kernel(hc_aot.MMA_EIGHT_ROWS, layer.lora_rank, layer.hc_count, layer.hyper_hidden_size)
                break
        else:
            raise ValueError("hc_down_silu_tile=16 requires an eligible fused BF16 HC down projection")
