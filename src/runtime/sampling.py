"""Dispatch opt-in greedy verification and fused probabilistic top-k verification."""

import os

import numpy as np


def _greedy(owner, logits, idx, draft_logits, draft_ids):
    """Each request ends in one bonus row. Mixed sampling policies use the stock verifier."""
    sampler = owner.sampler
    requests = len(idx)
    if not 0 < requests <= 16:
        return False
    states = sampler.sampling_states
    if requests == 1:
        if states.temperature.np[idx[0]] != 0 or states.num_logprobs[idx[0]] != -1:
            return False
    elif np.any(states.temperature.np[idx] != 0) or np.any(states.num_logprobs[idx] != -1):
        return False
    return (
        not owner.enable_adaptive_verification
        and owner.synthetic_conditional_rates is None
        and owner.watermark_key is None
        and not sampler.return_sampling_mask
        and getattr(sampler, "trace_replay_state", None) is None
        and sampler.logprobs_mode not in ("processed_logits", "processed_logprobs")
        and logits.device.type == "cuda" and logits.ndim == 2 and logits.stride(-1) == 1
        and str(logits.dtype) in ("torch.float16", "torch.bfloat16", "torch.float32")
        and owner.num_speculative_steps + 1 <= 32
        and requests <= logits.shape[0] <= requests * (owner.num_speculative_steps + 1)
        and 0 < logits.shape[1] <= 262144
        and draft_ids.ndim == 1 and draft_ids.shape[0] == logits.shape[0] and draft_ids.stride(0) == 1
        and (draft_logits is None or draft_logits.shape[-1] == logits.shape[-1])
    )


def eligible(owner, logits, idx):
    sampler = owner.sampler
    # Chunk processing passes a batch-global logprobs request to every chunk.
    # A chunk without local requests can still have a processed-logits consumer.
    if sampler.logprobs_mode in ("processed_logprobs", "processed_logits"):
        return False, "processed_logprobs_mode"
    if not owner.use_block_verification or owner.synthetic_conditional_rates is not None:
        return False, "verification_mode"
    if owner.watermark_key is not None:
        return False, "watermark"
    if getattr(sampler, "trace_replay_state", None) is not None:
        return False, "trace_replay"
    if sampler.return_sampling_mask:
        return False, "sampling_mask"
    if logits.ndim != 2 or logits.stride(-1) != 1 or logits.device.type != "cuda" or logits.shape[0] == 0:
        return False, "layout"
    if str(logits.dtype) not in ("torch.float32", "torch.float16", "torch.bfloat16"):
        return False, "dtype"
    states = sampler.sampling_states
    if np.any(states.num_logprobs[idx] != -1):
        return False, "requested_logprobs"
    k, p, t = states.top_k.np[idx], states.top_p.np[idx], states.temperature.np[idx]
    if np.any(k <= 0) or np.any(k >= logits.shape[1]):
        return False, "top_k_inactive"
    if np.any(~np.isfinite(t)) or np.any(t <= 0):
        return False, "greedy_or_invalid_temperature"
    if np.any(~np.isfinite(p)) or np.any(p <= 0) or np.any(p > 1):
        return False, "invalid_top_p"
    if np.any(states.min_p.np[idx] != 0):
        return False, "min_p"
    processors = sampler.logits_processors
    expected = (
        ("LogitBiasState", "use_logit_bias"),
        ("PenaltiesState", "use_penalty"),
        ("BadWordsState", "num_bad_words"),
    )
    if len(processors) != len(expected):
        return False, "custom_processors"
    for processor, (name, attribute) in zip(processors, expected):
        if type(processor).__name__ != name or not type(processor).__module__.startswith(
            "vllm.v1.worker.gpu.sample."
        ):
            return False, "custom_processors"
        values = getattr(processor, attribute)
        if attribute == "num_bad_words":
            values = values.np
        if np.any(values[idx]):
            return False, name
    budget = sampler.thinking_budget_state
    if budget.enabled and np.any(budget.use_thinking_budget[idx]):
        return False, "thinking_budget"
    return True, "eligible"


def try_verify(
    owner,
    logits,
    draft_logits,
    draft_sampled,
    pos,
    cu_num_logits,
    idx_mapping,
    idx_mapping_np,
    expanded_idx_mapping,
    expanded_local_pos,
    seq_lens_upper_bound_np,
    verify_draft_sampled,
):
    """Return the verified prefix or defer to the stock verifier for this chunk.

    Kernel modules load on the first supported call, after worker startup.
    """
    if os.environ.get("MBX_GREEDY_VERIFY") == "1" and _greedy(
        owner, logits, idx_mapping_np, draft_logits, verify_draft_sampled
    ):
        from ..kernels.sampling.greedy import verify

        # Includes min_tokens / banned EOS, penalties and any custom logit processors.
        processed = owner.sampler.apply_sampling_params(
            logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, draft_sampled,
            expanded_local_pos, seq_lens_upper_bound_np,
        )
        sampled, count = verify(processed, verify_draft_sampled, owner.num_speculative_steps, cu_num_logits)
        return processed, sampled, count
    if not eligible(owner, logits, idx_mapping_np)[0]:
        return None
    from ..kernels.sampling import make_filter, masked_rejection

    states = owner.sampler.sampling_states
    k = states.top_k.gpu
    p = states.top_p.gpu if np.any(states.top_p.np[idx_mapping_np] != 1.0) else None
    bits = make_filter(logits, expanded_idx_mapping, states.temperature.gpu, k, p)
    sampled, num_sampled = masked_rejection(
        logits,
        draft_logits,
        verify_draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        states.temperature.gpu,
        states.seeds.gpu,
        owner.num_speculative_steps,
        bits,
        use_fp64=owner.sampler.use_fp64_gumbel,
        use_block_verification=True,
    )
    # No supported caller consumes processed logits, logprobs or a sampling mask.
    return logits, sampled, num_sampled
