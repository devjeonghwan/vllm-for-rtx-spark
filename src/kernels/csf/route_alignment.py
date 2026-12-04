"""Pack short Marlin verification batches into eight-route expert blocks."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _maximum(left, right):
    return tl.maximum(left, right)


@triton.jit
def _align_routes(
    route_ids, sorted_ids, expert_ids, num_tokens_post_pad,
    NUM_ROUTES: tl.constexpr, WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    lane = tl.arange(0, WIDTH)
    expert = tl.load(route_ids + lane, lane < NUM_ROUTES, other=NUM_EXPERTS)
    expert = tl.where((expert >= 0) & (expert < NUM_EXPERTS), expert, NUM_EXPERTS)

    # Sort by expert, breaking ties with the original flattened route index.
    keys = tl.sort(expert * WIDTH + lane, descending=False)
    ordered_experts = keys // WIDTH
    previous = tl.gather(ordered_experts, tl.maximum(lane - 1, 0), 0)
    first = tl.where(ordered_experts != previous, lane, 0)
    run_start = tl.associative_scan(first, 0, _maximum)
    starts_block = (ordered_experts < NUM_EXPERTS) & ((lane - run_start) % BLOCK_SIZE == 0)

    # Compact the start indices. Every output block can then gather its routes
    # and substitute the native padding index when it reaches the next expert.
    starts = tl.sort(tl.where(starts_block, lane, WIDTH), descending=False)
    block_count = tl.sum(starts_block.to(tl.int32), 0)
    block_experts = tl.gather(ordered_experts, tl.minimum(starts, WIDTH - 1), 0)
    tl.store(num_tokens_post_pad, block_count * BLOCK_SIZE)
    tl.store(expert_ids + lane, tl.where(lane < block_count, block_experts, -1), lane < NUM_ROUTES)

    slot = tl.arange(0, WIDTH * BLOCK_SIZE)
    block = slot // BLOCK_SIZE
    source = tl.gather(starts, block, 0) + slot % BLOCK_SIZE
    key = tl.gather(keys, tl.minimum(source, WIDTH - 1), 0)
    valid = (source < WIDTH) & (key // WIDTH == tl.gather(block_experts, block, 0))
    tl.store(sorted_ids + slot, tl.where(valid, key % WIDTH, NUM_ROUTES), slot < NUM_ROUTES * BLOCK_SIZE)


def align_short_routes(topk_ids, block_size, num_experts):
    """Align a contiguous int32 route matrix with fewer routes than experts."""
    num_routes = topk_ids.numel()
    options = dict(dtype=torch.int32, device=topk_ids.device)
    sorted_ids = torch.empty(num_routes * block_size, **options)
    expert_ids = torch.empty(num_routes, **options)
    num_tokens_post_pad = torch.empty(1, **options)
    _align_routes[(1,)](
        topk_ids, sorted_ids, expert_ids, num_tokens_post_pad,
        num_routes, triton.next_power_of_2(num_routes), block_size, num_experts,
        num_warps=4,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad
