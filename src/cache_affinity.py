"""Keep a drained DFlash owner when a burst would discard substantial verified work."""
import logging

from .runtime.qwen_dual_cache import enabled


def keep_warm_owner(scheduler, request):
    if not enabled():
        return False
    params = request.sampling_params
    manager = scheduler.kv_cache_manager
    if (params is None or params.n != 1 or type(params.max_tokens) is not int
            or params.max_tokens < 1 or params.prompt_logprobs is not None
            or request.resumable or request.num_preemptions or request.num_computed_tokens
            or request.num_tokens != request.num_prompt_tokens or request.mm_features
            or request.prompt_embeds is not None or request.lora_request is not None
            or scheduler.connector is not None or scheduler.ec_connector is not None
            or not manager.prefix_cache_lookup_enabled(request)):
        return False

    # On the P14, cold prefill processed about 1.8k tokens/s. At 16
    # clients the measured DFlash/MTP decode gap was under 0.6 ms/token.
    # Price two input tokens per output token for every possible slot.
    # This uses the first admission's output limit as the burst estimate.
    budget = 2 * scheduler.scheduler_config.max_num_seqs * params.max_tokens
    limit = request.num_prompt_tokens - 1
    if limit < budget:
        return False
    # This is a read-only probe. The regular scheduler still performs its
    # own lookup, binds blocks and records stats when the request is admitted.
    _, hit, _ = manager.coordinator.find_longest_cache_hit(request.block_hashes, limit)
    if hit < budget:
        return False
    logging.getLogger("vllm.dual_cohort").info(
        "Retained DFlash for a queued burst with %d cached tokens (budget %d)", hit, budget
    )
    return True
