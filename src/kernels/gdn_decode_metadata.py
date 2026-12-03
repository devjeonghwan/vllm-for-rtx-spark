"""Stage a single RecoverSSM decode into the builder's existing CUDA graph buffers."""

from vllm.triton_utils import tl, triton


@triton.jit
def _stage_single_gdn_decode(
    block_table, table_stride, seq_lens, query_starts, accepted,
    state_indices, sequence_mask, token_indices, staged_starts, staged_accepted,
    query_tokens, STATE_WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    # RecoverSSM's aligned table supplies one checkpoint. The regular builder
    # broadcasts that checkpoint into the entire persistent state-index row.
    column = tl.maximum(tl.load(seq_lens) - 1, 0) // BLOCK_SIZE
    slot = tl.load(block_table + column * table_stride)
    lanes = tl.arange(0, TILE)
    tl.store(state_indices + lanes, slot, mask=lanes < STATE_WIDTH)
    tl.store(token_indices + lanes, lanes, mask=lanes < query_tokens)
    tl.store(sequence_mask, 1)
    tl.store(staged_accepted, tl.load(accepted))
    tl.store(staged_starts + lanes, tl.load(query_starts + lanes, lanes < 2, 0), lanes < 2)


def stage_single_decode(builder, meta, accepted, classified_drafts):
    """Return the base metadata for one unpadded decode, or defer to vLLM."""
    if (meta.num_reqs != 1 or meta.batch_size() != 1 or accepted is None
            or classified_drafts is None or classified_drafts.numel() != 1
            or meta.query_start_loc_cpu.numel() != 2
            or meta.query_start_loc.stride(0) != 1
            or meta.is_prefilling is None or bool(meta.is_prefilling[0])
            or builder.kv_cache_spec.num_speculative_blocks != 0
            or getattr(builder, "mamba_aligned_state_indices", None) is not None
            or meta.max_seq_len > meta.block_table_tensor.shape[1] * builder.kv_cache_spec.block_size):
        return None

    n = meta.num_actual_tokens
    state_width = builder.num_spec + 1
    if (not 0 < n <= state_width or not builder._stage_spec_decode(0, 0, 1, n)
            or meta.query_start_loc_cpu.tolist() != [0, n] or int(classified_drafts[0]) < 0):
        return None

    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    _stage_single_gdn_decode[(1,)](
        meta.block_table_tensor, meta.block_table_tensor.stride(1), meta.seq_lens,
        meta.query_start_loc, accepted, builder.spec_state_indices_tensor,
        builder.spec_sequence_masks, builder.spec_token_indx, builder.spec_query_start_loc,
        builder.num_accepted_tokens, n, state_width, builder.kv_cache_spec.block_size,
        triton.next_power_of_2(max(2, state_width)), num_warps=1,
    )
    return GDNAttentionMetadata(
        num_prefills=0, num_prefill_tokens=0, num_decodes=0, num_decode_tokens=0,
        num_spec_decodes=1, num_spec_decode_tokens=n, num_actual_tokens=n,
        spec_state_indices_tensor=builder.spec_state_indices_tensor[:1],
        spec_sequence_masks=builder.spec_sequence_masks[:1],
        spec_sequence_masks_cpu=classified_drafts >= 0,
        spec_token_indx=builder.spec_token_indx[:n],
        non_spec_token_indx=builder.non_spec_token_indx[:0],
        spec_query_start_loc=builder.spec_query_start_loc[:2],
        num_accepted_tokens=builder.num_accepted_tokens[:1],
        uniform_spec_sequence_length=n,
    )
