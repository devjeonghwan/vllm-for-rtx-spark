"""Select one prompt checkpoint from recently observed, chained vLLM block hashes."""
from collections import deque

from .runtime.qwen_dual_cache import enabled


class BranchHistory:
    # A single EngineCore owns this table. It retains no token IDs, KV blocks
    # or requests. Long prompts use evenly spaced digests to cover their whole extent.
    def __init__(self, capacity=16, max_hashes=8192):
        self.recent = deque(maxlen=capacity)
        self.max_hashes = max_hashes

    def observe(self, hashes, prompt_tokens, unit):
        count = min(len(hashes), prompt_tokens // unit)
        if count < 2:
            return 0
        longest = 0
        for stride, samples in self.recent:
            upper = min(len(samples), count // stride)
            first = longest // stride
            if first >= upper or samples[first] != hashes[(first + 1) * stride - 1]:
                continue
            # Each sparse checkpoint still includes every preceding token.
            # Return a lower bound on the true prefix when an input is long.
            low = first + 1
            while low < upper:
                mid = (low + upper) // 2
                if samples[mid] == hashes[(mid + 1) * stride - 1]:
                    low = mid + 1
                else:
                    upper = mid
            longest = low * stride
        stride = (count + self.max_hashes - 1) // self.max_hashes
        self.recent.append((stride, tuple(hashes[stride - 1:count:stride])))
        # The EAGLE target lookup requires one more hash unit as proof.
        return max(0, longest - 1) * unit


def mark(engine, request):
    if not enabled() or getattr(engine, "_cohort_owner", "dflash") != "dflash":
        return
    scheduler = engine.scheduler
    n = request.num_prompt_tokens
    sampling = request.sampling_params
    if (sampling is None or sampling.n != 1 or not isinstance(sampling.max_tokens, int)
            or sampling.max_tokens < 1 or sampling.prompt_logprobs is not None
            or request.num_tokens != n or request.num_preemptions or request.num_computed_tokens
            or request.resumable or request.prompt_token_ids is None or request.prompt_embeds is not None
            or request.mm_features or request.lora_request is not None or request.kv_transfer_params is not None
            or request.ec_transfer_params is not None or request.abort_immediately
            or not scheduler.kv_cache_manager.prefix_cache_lookup_enabled(request)):
        return
    history = getattr(scheduler, "_shared_branch_history", None)
    if history is None:
        from .dual_cohort import _shared_branch_geometry
        if not _shared_branch_geometry(scheduler):
            return
        scheduler._shared_branch_history = history = BranchHistory()
    unit = scheduler.hash_block_size
    ordinary = max(0, (n // unit - 1) * unit)
    if ordinary > 0 and ordinary + unit <= min(n, len(request.block_hashes) * unit):
        # Target attention proves one hash beyond the ordinary recurrent
        # state. The active DFlash SWA group must prove the state itself.
        request._shared_branch_tail_alias = ordinary
    boundary = history.observe(request.block_hashes, n, unit)
    if boundary == ordinary:
        boundary = 0
    from .chat_boundary import first_chat_boundary
    chat = first_chat_boundary(request.prompt_token_ids, unit)
    if chat != ordinary:
        boundary = max(boundary, chat)
    from .closed_chat import choose
    boundary = choose(history, request, unit, scheduler.mamba_state_block_size, chat, boundary)
    # A full physical boundary already has a checkpoint. Re-keying a
    # previous page after it has been promoted can invalidate older aliases.
    if boundary <= (n - 1) // scheduler.mamba_state_block_size * scheduler.mamba_state_block_size:
        return
    request._shared_branch_boundary = boundary
    request._shared_branch_epoch = getattr(scheduler, "_shared_branch_epoch", 0)
