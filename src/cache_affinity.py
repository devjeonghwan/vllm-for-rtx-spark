"""Estimate the cost of discarding reusable local Qwen prefix-cache blocks."""
from collections import deque
import logging
from time import monotonic

from .runtime.qwen_dual_cache import enabled


log = logging.getLogger("vllm.dual_cohort")


class _History:
    def __init__(self):
        self.output_tokens = 512
        self.residents = deque(maxlen=4)
        self.background_holds = 0
        self.has_long_prefix = False


def _eligible(scheduler, req):
    params = req.sampling_params
    return (params is not None and params.n == 1 and type(params.max_tokens) is int
            and params.max_tokens > 0 and params.prompt_logprobs is None
            and not req.resumable and not req.num_preemptions and not req.mm_features
            and req.prompt_embeds is None and req.lora_request is None and not req.abort_immediately
            and scheduler.connector is None and scheduler.ec_connector is None
            and scheduler.kv_cache_manager.prefix_cache_lookup_enabled(req))


def remember_completion(scheduler, request):
    """Observe a normal completion before the scheduler releases the request."""
    if not enabled() or not _eligible(scheduler, request) or not request.num_output_tokens:
        return
    hist = getattr(scheduler, "_cohort_cache_history", None)
    if hist is None:
        scheduler._cohort_cache_history = hist = _History()
    if request.num_prompt_tokens + request.num_output_tokens >= 2048:
        hist.has_long_prefix = True
    # The API limit is an upper bound. One terse tool reply or one long
    # generation should not determine the predicted length of the next burst.
    if request.num_output_tokens < request.sampling_params.max_tokens or request.num_output_tokens >= 256:
        observed = min(2048, max(256, request.num_output_tokens))
        hist.output_tokens = (3 * hist.output_tokens + observed) // 4
    unit = scheduler.hash_block_size
    count = min(request.num_prompt_tokens // unit, len(request.block_hashes))
    if count * unit < 16384:
        return
    # A coordinator probe needs the chained hashes, including the extra EAGLE
    # proof unit. Retain only hashes, never requests, token IDs or KV blocks.
    count = min(count, 16384)
    hashes = tuple(request.block_hashes[:count])
    # Collapse exact repeats and extensions without merging independent chats
    # which share an initial system message.
    for entry in tuple(hist.residents):
        old = entry[1]
        end = min(count, len(old)) - 1
        if hashes[end] == old[end]:
            hist.residents.remove(entry)
    hist.residents.append((monotonic(), hashes))
    hist.background_holds = 2


def clear_residents(scheduler):
    hist = getattr(scheduler, "_cohort_cache_history", None)
    if hist is not None:
        hist.residents.clear()
        hist.background_holds = 0
        hist.has_long_prefix = False


def _common_hash_count(a, b, count):
    # vLLM's digests chain the entire preceding prefix, including cache salt.
    lo, hi = 0, min(len(a), len(b), count)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[mid - 1] == b[mid - 1]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _hold_resident(hist, manager, unit, budget, owner):
    if hist is None or not hist.background_holds or not hist.residents:
        return False
    now = monotonic()
    while hist.residents and now - hist.residents[0][0] >= 300:
        hist.residents.popleft()
    if manager.usage >= 0.85:
        return False
    # An unrequested chat may never return. Charge a larger discount to it
    # and allow at most two background bursts before reconsidering a switch.
    threshold = budget * 4
    remaining = sum(len(hashes) * unit - 1 for _, hashes in hist.residents)
    saved = 0
    verified = []
    for entry in reversed(tuple(hist.residents)):
        if saved + remaining < threshold:
            break
        _, hashes = entry
        limit = len(hashes) * unit - 1
        remaining -= limit
        _, hit, _ = manager.coordinator.find_longest_cache_hit(hashes, limit)
        if not hit:
            hist.residents.remove(entry)
            continue
        # Two completed turns may share a long prefix. Count their union
        # only up to the hit length independently verified for each turn.
        common = max((_common_hash_count(hashes, prior, min(hit, prior_hit) // unit)
                      for prior, prior_hit in verified), default=0) * unit
        saved += hit - common
        if saved >= threshold:
            hist.background_holds -= 1
            log.info("Retained %s proposer for recent resident prefixes: %d distinct reusable tokens (budget %d)",
                     owner, saved, threshold)
            return True
        verified.append((hashes, hit))
    return False


def keep_warm_owner(scheduler, request, peers=(), *, owner="dflash", demand=1):
    """Price the gathered admissions against a cold owner switch, without binding blocks."""
    if not enabled() or scheduler.connector is not None or scheduler.ec_connector is not None:
        return False
    requests = (request, *peers)
    width = min(scheduler.scheduler_config.max_num_seqs, max(1, demand, len(requests)))
    hist = getattr(scheduler, "_cohort_cache_history", None)
    expected = hist.output_tokens if hist is not None else 512
    output = expected * max(0, width - len(requests))
    eligible = []
    for req in requests:
        if _eligible(scheduler, req) and req.num_computed_tokens == 0 and req.num_tokens == req.num_prompt_tokens:
            output += min(req.sampling_params.max_tokens, expected)
            eligible.append(req)
        else:
            output += expected
    # At C2, price 12 input tokens per output token across the two
    # branches. At C16, preserve the previous two-input-tokens-per-slot
    # budget without charging the slot count again for each gathered request.
    price = max(12 * min(width, 2), 2 * width)
    budget = (price * output + width - 1) // width
    unit = scheduler.hash_block_size
    manager = scheduler.kv_cache_manager
    saved = 0
    remaining = sum(req.num_prompt_tokens - 1 for req in eligible)
    for i, req in enumerate(eligible):
        if saved + remaining < budget:
            break
        limit = req.num_prompt_tokens - 1
        remaining -= limit
        if not req.block_hashes or limit <= 0:
            continue
        # At small widths DFlash can reuse the first sibling's fresh checkpoint
        # even when neither sibling has a hit from a previous turn.
        shared = 0
        if owner == "dflash" and 2 <= width <= 4:
            shared_blocks = max((_common_hash_count(prior.block_hashes, req.block_hashes,
                                 min(prior.num_prompt_tokens, req.num_prompt_tokens) // unit)
                                 for prior in eligible[:i]), default=0)
            # The target EAGLE cache needs a further hash unit as proof.
            shared = max(0, shared_blocks - 1) * unit
            # Native MTP can also reuse whole recurrent pages from a sibling
            # in a long prompt. Bound the advantage attributed to DFlash.
            shared = min(shared, 2 * scheduler.mamba_state_block_size)
        if saved + shared >= budget:
            log.info("Retained %s proposer for %d requests: %d reusable tokens including a shared prefix (budget %d)",
                     owner, width, saved + shared, budget)
            return True
        _, hit, _ = manager.coordinator.find_longest_cache_hit(req.block_hashes, limit)
        saved += max(shared, hit)
        if saved >= budget:
            log.info("Retained %s proposer for %d requests: %d reusable tokens (budget %d)",
                     owner, width, saved, budget)
            return True
    return width <= 2 and _hold_resident(hist, manager, unit, budget, owner)
