"""Choose when a burst of short prompts can prefill together on the Qwen hybrid cache."""

from itertools import chain, islice


def prefill_short_burst(scheduler, request):
    if (scheduler.connector is not None or not scheduler.mamba_partial_cache_hit
            or not scheduler.kv_cache_manager.enable_caching or scheduler.hash_block_size != 16
            or request.num_computed_tokens or request.num_output_tokens
            or not 16 <= request.num_prompt_tokens < 64
            or len(scheduler.running) + len(scheduler.waiting) < 8):
        return False

    # Reusing an identical short prompt is cheaper than repeating its prefill.
    # Four distinct inputs make batching a new prefill worthwhile in this profile.
    prompts = set()
    for pending in islice(chain((request,), scheduler.running, scheduler.waiting), 20):
        if pending.prompt_token_ids and 16 <= pending.num_prompt_tokens < 64:
            prompts.add(tuple(pending.prompt_token_ids[:64]))
            if len(prompts) >= 4:
                return True
    return False
