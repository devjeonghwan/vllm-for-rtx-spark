"""A single native target with two strictly verified, independently resident proposers."""
from contextlib import contextmanager
from copy import copy
import logging
import os
from queue import Empty
from time import perf_counter_ns

from .ingress_handoff import is_unconstrained_greedy
from .runtime.qwen_dual_cache import enabled


log = logging.getLogger("vllm.dual_cohort")
DFLASH_FIELDS = ("_rtx_json_draft", "_sampled_query_slots", "_deep_dflash", "_dflash2_confidence")
SCHED_FIELDS = ("_deep_c16", "_dflash_sampled_costs", "dynamic_sd_lookup")


def active(engine):
    scheduler = engine.scheduler
    return (engine.batch_queue or scheduler.requests or scheduler.has_requests()
            or scheduler.deferred_frees or scheduler.num_waiting_for_streaming_input)


def handle_idle_input(engine, message, add_type):
    if (message[0] != add_type or not message[1][0].sampling_params or message[1][0].abort_immediately
            or active(engine) or not engine.is_running()):
        engine._handle_client_request(*message)
        return
    messages = [message]
    backlogged = not engine.input_queue.empty()
    typed = getattr(engine, "_ingress_typed_ready", False)
    first_request = message[1][0]
    # A second HTTP request can still be tokenizing. Start the first long
    # prefill immediately if the prefixes are independent and this owner has
    # no prior long prefix for the late arrival to reuse.
    wait_for_long_peer = (typed and getattr(engine, "_cohort_owner", "dflash") == "dflash"
                          and first_request.num_prompt_tokens >= 2048)
    history = getattr(engine.scheduler, "_cohort_cache_history", None)
    independent = (wait_for_long_peer and getattr(first_request, "rtx_independent_peers", False)
                   and not (history and history.has_long_prefix))
    deadline = perf_counter_ns() + (20_000_000 if wait_for_long_peer else 3_000_000)
    requests = [first_request]
    scopes = {getattr(first_request, "rtx_frontend_scope", 0) // 2}
    all_greedy = is_unconstrained_greedy(first_request)
    while len(messages) < 16:
        try:
            if backlogged or independent or len(requests) >= 2:
                next_message = engine.input_queue.get_nowait()
            else:
                remaining = deadline - perf_counter_ns()
                if remaining <= 0:
                    break
                next_message = engine.input_queue.get(timeout=remaining / 1e9)
        except Empty:
            break
        messages.append(next_message)
        if next_message[0] != add_type:
            break
        req = next_message[1][0]
        if not req.sampling_params or req.abort_immediately:
            break
        all_greedy = all_greedy and is_unconstrained_greedy(req)
        # Expanded outputs from one public request have one scope. Unknown
        # non-HTTP admissions keep their ordinary per-message FIFO semantics.
        scope = getattr(req, "rtx_frontend_scope", 0) // 2
        if not scope or scope not in scopes:
            requests.append(req)
            scopes.add(scope)
    # Concurrent plain greedy requests can share the parallel DFlash verifier.
    engine._cohort_gather_owner = "mtp" if typed or (len(requests) >= 2 and not all_greedy) else "dflash"
    engine._cohort_peers = tuple(requests[1:])
    try:
        for kind, data in messages:
            engine._handle_client_request(kind, data)
    finally:
        engine._cohort_gather_owner = None
        engine._cohort_peers = ()


def _shared_branch_geometry(scheduler):
    from .inactive_swa import _check_plan
    coord = scheduler.kv_cache_manager.coordinator
    cfg = coord.kv_cache_config
    _check_plan(cfg, "dflash")
    groups, managers = cfg.kv_cache_groups, coord.single_type_managers
    model = scheduler.vllm_config.model_config.hf_text_config
    # Nothing about group layout or EAGLE policy is mutated. The private raw ring
    # is not cacheable; all reused boundaries are whole QSA compression groups.
    return (type(coord).__name__ == "HybridKVCacheCoordinator"
            and coord.eagle_group_ids == {4, 5} and coord.num_reprefillable_tokens == 0
            and coord.hash_block_size == 16 and coord.enable_partial_hash_hits
            and scheduler.use_eagle_block_drop and scheduler.num_prefill_lookahead == 1
            and scheduler.mamba_state_block_size == 6912 and scheduler.mamba_partial_cache_hit
            and scheduler.mamba_has_prefill_checkpoint_blocks and scheduler.mamba_prefill_checkpoint_alignment == 64
            and scheduler.connector is None and scheduler.ec_connector is None
            and model.indexer_compress_ratio == 4 and model.indexer_budget >= 1728
            and scheduler.vllm_config.cache_config.use_replayssm and scheduler.mamba_shared_prefix_checkpoint is False
            and all(m.block_size == 6912 and m.mamba_cache_mode == 'align' and m.drop_eagle_checkpoint_block
                    and m.num_speculative_blocks == 0 and m.has_prefill_checkpoint_blocks
                    and m.kv_cache_spec.num_prefill_checkpoint_blocks == 1 for m in managers[:4])
            and not groups[4].kv_cache_spec.prefix_cacheable
            and managers[5].use_eagle and managers[5].block_size == 6912
            and type(managers[6]).__name__ == "SlidingWindowManager" and not managers[6].use_eagle
            and managers[6].block_size == 1728 and managers[6].sliding_window == 2048
            and [(g.group_ids, g.use_eagle) for g in coord.attention_groups if 5 in g.group_ids] == [([5], True)])

def switch_before_admission(engine, request):
    if getattr(engine, "_cohort_poisoned", False):
        raise RuntimeError("Incomplete proposer transition; engine restart required")
    if not request.sampling_params or request.abort_immediately:
        return
    owner = getattr(engine, "_cohort_owner", "dflash")
    wanted = getattr(engine, "_cohort_gather_owner", None) or owner
    if wanted == owner or active(engine):
        return
    scheduler = engine.scheduler
    from .cache_affinity import keep_warm_owner
    peers = getattr(engine, "_cohort_peers", ())
    demand = max(1 + len(peers), 2 if getattr(engine, "_ingress_typed_ready", False) else 1)
    if keep_warm_owner(scheduler, request, peers, owner=owner, demand=demand):
        return
    if scheduler.connector is not None or scheduler.ec_connector is not None:
        raise RuntimeError("Dual admission requires local prefix blocks")
    rpc = engine.model_executor.collective_rpc
    if rpc("dual_cohort_drained") != [True]:
        return
    if not engine.reset_prefix_cache(reset_running_requests=False, reset_connector=False):
        return
    if not hasattr(scheduler, "_cohort_dflash_fields"):
        scheduler._cohort_dflash_fields = tuple(getattr(scheduler, key) for key in SCHED_FIELDS)
    engine._cohort_poisoned = True
    if rpc("dual_cohort_select", args=(wanted,)) != [wanted]:
        raise RuntimeError("Worker did not confirm proposer ownership")
    fields = scheduler._cohort_dflash_fields if wanted == "dflash" else (None, (), None)
    for key, value in zip(SCHED_FIELDS, fields, strict=True):
        setattr(scheduler, key, value)
    from .inactive_swa import core_switch
    core_switch(scheduler, wanted)
    engine._cohort_owner = wanted
    engine._cohort_poisoned = False
    log.info("Switched Qwen proposer from %s to %s after draining and resetting the prefix cache", owner, wanted)


def on_gpu_drained(runner):
    return not runner.req_states.req_id_to_index and runner.execute_model_state is None


def select_owner(runner, owner):
    import torch
    if owner not in ("mtp", "dflash") or not on_gpu_drained(runner):
        raise RuntimeError("Worker slots or verification work are still live")
    torch.cuda.synchronize(runner.device)
    if not hasattr(runner, "_cohort_dflash_fields"):
        runner._cohort_dflash_fields = tuple(getattr(runner, key) for key in DFLASH_FIELDS)
    chosen = runner._cohort_dflash if owner == "dflash" else runner._cohort_mtp
    fields = runner._cohort_dflash_fields if owner == "dflash" else (None,) * len(DFLASH_FIELDS)
    for key, value in zip(DFLASH_FIELDS, fields, strict=True):
        setattr(runner, key, value)
    runner.speculator = chosen
    runner.speculative_config = chosen.speculative_config
    runner._mbx_depth = chosen._mbx_depth
    runner.structured_outputs_worker._mbx_depth = chosen._mbx_depth
    # New slots start without proposals. The first proposal fills the selected
    # owner's private q before a subsequent target verification can read it.
    with torch.inference_mode():
        runner.req_states.draft_tokens.fill_(-1)
    torch.cuda.synchronize(runner.device)
    # No queued executor result or CPU validation may still refer to the
    # preceding owner's last asynchronous structured-output transfer here.
    runner.draft_tokens_handler.req_ids = []
    runner.draft_tokens_handler.draft_tokens_np = None
    runner.draft_tokens_handler.num_draft_tokens = 0
    from .inactive_swa import worker_switch
    worker_switch(runner, owner)
    log.warning("Portable Qwen owner=%s target=%x draft=%x", owner, id(runner.model), id(chosen))
    return owner


def native_config(base):
    from vllm.config import SpeculativeConfig
    primary = base.speculative_config
    parallel = base.parallel_config
    options = base.additional_config["rtx_spark"]
    if (not enabled() or primary is None or primary.method != "dflash" or primary.num_speculative_tokens != 7
            or base.model_config.architectures != ["Qwen4ExpForConditionalGeneration"]
            or primary.draft_model_config.architectures != ["DFlash2DraftModel"]
            or primary.num_speculative_tokens_per_batch_size != [(1, 7, 7), (8, 16, 3)]
            or parallel._api_process_count != 1
            or primary.rejection_sample_method != "block" or primary.draft_sample_method != "probabilistic"
            or primary.disable_eagle_block_drop or primary.enable_adaptive_verification
            or base.lora_config or base.kv_transfer_config or base.ec_transfer_config
            or not base.cache_config.enable_prefix_caching
            or base.scheduler_config.max_num_seqs != 16
            or options.get("target_attention_projections", {}).get("input") != "nvfp4"
            or any(getattr(parallel, name) != 1 for name in ("tensor_parallel_size",
                    "pipeline_parallel_size", "data_parallel_size", "decode_context_parallel_size",
                    "prefill_context_parallel_size"))):
        raise ValueError("Expected strict TP1/PP1/CP1, local A4, C16 dual-proposer profile")
    native = copy(base)
    native.speculative_config = SpeculativeConfig(
        method="mtp", num_speculative_tokens=7, max_model_len=base.model_config.max_model_len,
        target_model_config=base.model_config, target_parallel_config=parallel,
        revision=base.model_config.revision, code_revision=base.model_config.code_revision,
        rejection_sample_method="block", draft_sample_method="probabilistic")
    if native.speculative_config.draft_model_config.architectures != ["Qwen4ExpMTP"]:
        raise RuntimeError("Secondary speculator resolved to an unexpected original architecture")
    native.additional_config = dict(base.additional_config)
    native.additional_config["rtx_spark"] = {
        **{k: v for k, v in options.items() if not k.startswith("dflash2_")},
        "draft_fp8": True, "draft_head2": True}
    if native.compilation_config.static_forward_context is not base.compilation_config.static_forward_context:
        raise RuntimeError("Both owners need the same physical static attention registry")
    return native


@contextmanager
def native_draft_environment():
    from .runtime import resources_root
    basis = resources_root() / "recipes/qwen3_8_flash_next/qwen3.8-head2.basis.pt"
    if not basis.is_file():
        raise FileNotFoundError(basis)
    settings = {"MBX_DRAFT_FP8": "1", "MBX_DRAFT_HEAD2": str(basis),
                "MBX_DRAFT_HEAD2_K": "2048", "MBX_DRAFT_HEAD2_SCORER": "fp8"}
    prior = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        yield
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def load_native(runner):
    import time
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.gpu.spec_decode import init_speculator
    config = native_config(runner.vllm_config)
    runner._cohort_dflash = runner.speculator
    started = time.monotonic()
    before_bytes = torch.cuda.memory_allocated(runner.device)
    with native_draft_environment(), set_current_vllm_config(config):
        native = init_speculator(config, runner.device, runner.req_states)
        native.load_model(runner.model)
    dflash = runner._cohort_dflash
    trunk = runner.model.get_language_model().model
    hc = runner.model.get_mtp_target_hidden_states()
    aux = tuple(trunk.aux_hidden_state_layers)
    if (hc is None or tuple(hc.shape) != (runner.max_num_tokens, 10240) or not hc.is_cuda
            or aux != (6, 16, 26, 36, 46)):
        raise RuntimeError("Physical target did not retain the native HC4 and five DFlash tap outputs")
    if (not native.draft_attn_layer_names or not dflash.draft_attn_layer_names
            or not all("mtp.layers.48." in name for name in native.draft_attn_layer_names)
            or native.draft_attn_layer_names & dflash.draft_attn_layer_names
            or native.draft_logits is None or dflash.draft_logits is None
            or native.draft_logits.untyped_storage().data_ptr() == dflash.draft_logits.untyped_storage().data_ptr()
            or native.draft_logits.shape != dflash.draft_logits.shape
            or native.vllm_config.model_config is not dflash.vllm_config.model_config):
        raise RuntimeError("Draft ownership, separate q/KV, or shared target checks failed")
    runner._cohort_mtp = native
    from .kernels.dflash2.proposal_head import attach
    attach(dflash,native)
    log.warning("Cohort ready to plan KV. target=%x dflash=%s native=%s q=%s/%s hc=%s aux=%s",
                id(runner.model), sorted(dflash.draft_attn_layer_names),
                sorted(native.draft_attn_layer_names), dflash.draft_logits.dtype, native.draft_logits.dtype,
                tuple(hc.shape), aux)
    log.warning("Cohort secondary load seconds=%.3f incremental_allocated_bytes=%d reserved_bytes=%d",
                time.monotonic()-started, torch.cuda.memory_allocated(runner.device)-before_bytes,
                torch.cuda.memory_reserved(runner.device))
    from .qsa_workspace import activate
    activate(runner)


def flag_native_groups(specs, groups):
    required = {name for name in specs if "mtp.layers.48." in name}
    if not required:
        raise RuntimeError("Native draft KV missing from the shared physical plan")
    found = set()
    for group in groups:
        native = required.intersection(group.layer_names)
        if native:
            group.is_eagle_group = True
            found.update(native)
    if found != required:
        raise RuntimeError(f"Native draft KV groups missing: {required - found}")


def verify_ingress_capture(runner):
    """Read the captured plan and both proposers once when the worker becomes ready."""
    import torch
    native = runner._cohort_mtp
    model = native.model
    head = model._mbx_head2
    target_lm = runner.model.get_language_model()
    target_head = getattr(target_lm, "lm_head", None)
    if target_head is None:
        target_head = runner.model.lm_head
    if ((head.k, head.V, head.H) != (2048, 248320, 2560) or tuple(head.P.shape) != (2560, 256)
            or head.fp4 or head.fmt != "dense" or head.W.dtype != torch.bfloat16
            or head.W.data_ptr() != model.lm_head.weight.data_ptr()
            or head.W.data_ptr() != target_head.weight.data_ptr()
            or native.draft_logits.dtype != torch.bfloat16
            or native.draft_logits.data_ptr() == runner._cohort_dflash.draft_logits.data_ptr()):
        raise ValueError("Unexpected original native shortlist or shared target")
    def captured_rows(manager):
        return sorted({d.num_tokens for d in manager.graphs if d.num_reqs == 16 and d.num_active_loras == 0
                       and d.num_ubatches == 1 and d.uniform_token_count and d.num_tokens == 16 * d.uniform_token_count})
    target_rows = captured_rows(runner.cudagraph_manager)
    native_rows = captured_rows(native.prefill_cudagraph_manager)
    if not target_rows or not native_rows:
        raise ValueError("Missing C16 capture inventory")
    log.warning("Portable Qwen ingress blocks=%d bytes=%d target=%x target_rows=%s native_rows=%s native_head=%d",
                runner.kv_cache_config.num_blocks, runner.vllm_config.cache_config.kv_cache_memory_bytes,
                id(runner.model), target_rows, native_rows, head.k)
