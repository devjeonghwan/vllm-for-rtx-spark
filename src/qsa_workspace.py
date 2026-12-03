"""Share sequential target selection scratch before memory profiling and graph capture."""

from hashlib import sha256
from pathlib import Path
import sys


ROWS = 8192
PITCH = 2052
SCRATCH_BYTES = ROWS * PITCH * 4
BLOCKS = 129
ARENA_BYTES = BLOCKS * 104_841_216
INDICES = tuple(range(3, 48, 4))
MODULE = "vllm.models.qwen4_exp.nvidia."
NATIVE_KEY = "mtp.layers.48.self_attn.attn"
SOURCE = {
    "model.py": "e13f629ecd5f10e0c78e975f36e2507ea2945b8dbe8ef02923e40defc7166e3f",
    "qsa.py": "7cad0f6d7553eaf9734b99c50f687e5d5829b72713dfcaa9f6c21936d91232fe",
    "indexer_qsa.py": "5ec55e6f17cc8f8b5bae9cb1b1032fed2d214eb7428252938ada00fc1aee0832",
    "ops/qsa.py": "6a41ab3e8af9f6579dd64c7c5b08364f2df558061a1d2a57cef74cb5c2ea18bb",
    "ops/qsa_indexer.py": "4d09eb2f409e7cd71c7849c4f3bdd71d722bce6feaccb558f7ae67ac2d489a2b",
    "mtp.py": "f98e079a4e566bc4c5710a45bedf4426d1572a9c3ae4392aed5411a948e99147",
}


def _type_name(obj):
    cls = type(obj)
    return f"{cls.__module__}.{cls.__name__}"


def _sources(runner):
    from vllm.models.qwen4_exp.nvidia import mtp, qsa

    root = Path(qsa.__file__).resolve(strict=True).parent
    for name, digest in SOURCE.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unrecognized selection-workspace producer or consumer in {name}")
    path = (root / "mtp.py").resolve(strict=True)
    if (Path(mtp.__file__).resolve(strict=True) != path
            or Path(mtp.__spec__.origin).resolve(strict=True) != path
            or type(runner._cohort_mtp.model) is not mtp.Qwen4ExpMTP
            or sys.modules.get(mtp.Qwen4ExpMTP.__module__) is not mtp):
        raise ValueError("Loaded native proposer differs from the checked source")


def _check_runner(runner, torch):
    cfg = runner.vllm_config
    pc = cfg.parallel_config
    sizes = ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
             "prefill_context_parallel_size", "decode_context_parallel_size")
    if (pc.use_ubatching or pc.enable_dbo or pc.ubatch_size not in (0, 1)
            or pc.enable_eplb or pc.enable_expert_parallel
            or any(getattr(pc, field) != 1 for field in sizes)
            or runner.ubatch_runner is not None or runner.use_pp
            or any(value is not None for value in (cfg.lora_config, cfg.kv_transfer_config, cfg.ec_transfer_config))
            or (cfg.scheduler_config.max_num_batched_tokens, cfg.scheduler_config.max_num_seqs) != (ROWS, 16)
            or cfg.model_config.max_model_len != 262144 or cfg.cache_config.kv_cache_memory_bytes != ARENA_BYTES
            or str(cfg.compilation_config.cudagraph_mode).split(".")[-1] != "FULL_AND_PIECEWISE"):
        raise ValueError("Expected the single-worker, 129-block dual Qwen configuration")
    if (_type_name(runner) != "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
            or _type_name(runner.model) != MODULE + "model.Qwen4ExpForConditionalGeneration"
            or not hasattr(runner, "_cohort_mtp") or not hasattr(runner, "_cohort_dflash")):
        raise ValueError("Both proposers must be loaded on the original target")
    if (sys.platform != "win32" or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(runner.device) != (12, 1)):
        raise ValueError("Expected Windows SM121 before graph capture")


def _owners(runner, torch):
    trunk = runner.model.get_language_model().model
    if (_type_name(trunk) != MODULE + "model.Qwen4ExpModel" or len(trunk.layers) != 48
            or hasattr(trunk, "topk_indices_buffer")):
        raise ValueError("Unexpected target trunk or non-layer selection buffer")
    registry = runner.vllm_config.compilation_config.static_forward_context
    owners = {}
    bases = set()
    for index, block in enumerate(trunk.layers):
        layer = getattr(block, "self_attn", None)
        if index not in INDICES:
            if hasattr(layer, "topk_indices_buffer"):
                raise ValueError("Unexpected target selection layer")
            continue
        key = f"language_model.model.layers.{index}.self_attn.attn"
        if (_type_name(block) != MODULE + "model.Qwen4ExpDecoderLayer"
                or _type_name(layer) != MODULE + "qsa.Qwen4ExpQSAAttention"
                or registry.get(key) is not layer or layer.layer_name != key
                or _type_name(layer.impl) != MODULE + "qsa.Qwen4ExpQSAFlashAttentionImpl"
                or type(layer.indexer).__module__ != MODULE + "indexer_qsa"
                or layer.indexer.skip_topk is not False or layer.indexer.packed_output_width != PITCH
                or "topk_indices_buffer" not in layer._non_persistent_buffers_set):
            raise ValueError(f"Unexpected target writer or consumer at {index}")
        buf = layer.topk_indices_buffer
        storage = buf.untyped_storage()
        ptr = storage.data_ptr()
        if (buf is not layer._buffers["topk_indices_buffer"] or buf.device != runner.device
                or buf.dtype != torch.int32 or tuple(buf.shape) != (ROWS, PITCH)
                or tuple(buf.stride()) != (PITCH, 1) or buf.storage_offset() != 0
                or ptr != buf.data_ptr() or not ptr or storage.nbytes() != SCRATCH_BYTES or ptr in bases):
            raise ValueError(f"Unexpected target scratch allocation at {index}")
        owners[key] = layer
        bases.add(ptr)
    registered = {key for key, module in registry.items() if getattr(module, "topk_indices_buffer", None) is not None}
    if registered != set(owners) | {NATIVE_KEY} or NATIVE_KEY not in runner._cohort_mtp.draft_attn_layer_names:
        raise ValueError("Target and native selection buffer registry changed")
    native_ptr = registry[NATIVE_KEY].topk_indices_buffer.untyped_storage().data_ptr()
    if not native_ptr or native_ptr in bases or len(bases) != 12:
        raise ValueError("Expected 12 target buffers and independent native scratch")

    # Detect registered aliases, including parameter views with nonzero offset.
    expected = {id(module): module.topk_indices_buffer.data_ptr() for module in owners.values()}
    seen = {}
    for model in (runner.model, runner._cohort_mtp.model, runner._cohort_dflash.model):
        for module in model.modules():
            for tensors, is_buffer in ((module._buffers, True), (module._parameters, False)):
                for name, tensor in tensors.items():
                    if tensor is None or tensor.device != runner.device:
                        continue
                    ptr = tensor.untyped_storage().data_ptr()
                    if ptr in bases:
                        if not is_buffer or name != "topk_indices_buffer" or expected.get(id(module)) != ptr:
                            raise ValueError("A parameter or another buffer still references target scratch")
                        seen[id(module)] = ptr
    if seen != expected:
        raise ValueError("Selection owners differ between the target and compiled registry")
    return owners, native_ptr


def _bind(layers):
    prior = [layer.topk_indices_buffer for layer in layers]
    shared = prior[0]
    try:
        for layer in layers[1:]:
            layer.topk_indices_buffer = shared
        if any(layer.topk_indices_buffer is not shared or layer._buffers["topk_indices_buffer"] is not shared
               for layer in layers):
            raise RuntimeError("Target failed to register the shared scratch buffer")
    except BaseException:
        for layer, original in zip(layers, prior, strict=True):
            layer.topk_indices_buffer = original
        raise


def activate(runner):
    """Run after loading both proposers, before profiling, KV sizing or graph capture."""
    import torch

    if hasattr(runner, "_dual_head2_workspace"):
        raise ValueError("Target workspace already initialized")
    _check_runner(runner, torch)
    _sources(runner)
    owners, native_ptr = _owners(runner, torch)
    before = torch.cuda.memory_allocated(runner.device)
    _bind(list(owners.values()))
    shared_ptr = next(iter(owners.values())).topk_indices_buffer.data_ptr()
    if before - torch.cuda.memory_allocated(runner.device) < 11 * SCRATCH_BYTES:
        raise RuntimeError("Allocator retained expected released target scratch")
    torch.cuda.empty_cache()
    runner._dual_head2_workspace = (id(runner.model), {k: id(v) for k, v in owners.items()}, shared_ptr, native_ptr)


def after_graphs(runner):
    """Check that KV allocation and graph capture preserved the two scratch owners."""
    target_id, owners, shared_ptr, native_ptr = runner._dual_head2_workspace
    registry = runner.vllm_config.compilation_config.static_forward_context
    if (id(runner.model) != target_id or runner.ubatch_runner is not None
            or any(id(registry[k]) != owner or registry[k].topk_indices_buffer.data_ptr() != shared_ptr
                   for k, owner in owners.items())
            or registry[NATIVE_KEY].topk_indices_buffer.untyped_storage().data_ptr() != native_ptr):
        raise ValueError("Graph capture changed a selection buffer or its registered owner")
    arenas = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in runner.kv_caches}
    if (runner.kv_cache_config.num_blocks != BLOCKS or list(arenas.values()) != [ARENA_BYTES]
            or runner.vllm_config.cache_config.kv_cache_memory_bytes != ARENA_BYTES):
        raise ValueError("Expected the original contiguous 129-block dual KV arena")
