"""Exact greedy verification of ragged draft prefixes on the V2 worker."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _tile_argmax(logits, maxima, ids, row, tile, row_stride, col_stride,
                 vocab, SCRATCH_STRIDE: tl.constexpr, SIZE: tl.constexpr):
    tokens = tile * SIZE + tl.arange(0, SIZE)
    values = tl.load(logits + row * row_stride + tokens * col_stride,
                     mask=tokens < vocab, other=-float("inf")).to(tl.float32)
    value, index = tl.max(values, axis=0, return_indices=True)
    tl.store(maxima + row * SCRATCH_STRIDE + tile, value)
    tl.store(ids + row * SCRATCH_STRIDE + tile, tile * SIZE + index)


@triton.jit
def _local_kernel(logits, maxima, ids, offsets, row_stride, col_stride, vocab,
                  ROWS: tl.constexpr, BATCHED: tl.constexpr,
                  DRAFT_TILES: tl.constexpr, BONUS_TILES: tl.constexpr):
    # Match the pinned verifier's tile sizes, tie breaks and handling of NaNs.
    pid = tl.program_id(0)
    if BATCHED:
        request = tl.program_id(1)
        start = tl.load(offsets + request)
        end = tl.load(offsets + request + 1)
    else:
        start, end = 0, ROWS
    start_bonus = (ROWS - 1) * DRAFT_TILES
    if pid >= start_bonus:
        _tile_argmax(logits, maxima, ids, end - 1, pid - start_bonus,
                     row_stride, col_stride, vocab, BONUS_TILES, 1024)
    else:
        row = start + pid // DRAFT_TILES
        if not BATCHED or row < end - 1:
            _tile_argmax(logits, maxima, ids, row, pid % DRAFT_TILES,
                         row_stride, col_stride, vocab, BONUS_TILES, 8192)


@triton.jit
def _accept_kernel(maxima, ids, draft, sampled, count, offsets, ROWS: tl.constexpr,
                   BATCHED: tl.constexpr, OUT_STRIDE: tl.constexpr, DRAFT_TILES: tl.constexpr,
                   BONUS_TILES: tl.constexpr, PAD_ROWS: tl.constexpr, PAD_TILES: tl.constexpr):
    request = tl.program_id(0)
    if BATCHED:
        start = tl.load(offsets + request)
        rows = tl.load(offsets + request + 1) - start
    else:
        start, rows = 0, ROWS
    row = tl.arange(0, PAD_ROWS)
    tile = tl.arange(0, PAD_TILES)
    limits = tl.where(row == rows - 1, BONUS_TILES, DRAFT_TILES)
    base = (start + row) * BONUS_TILES
    scores = tl.load(maxima + base[:, None] + tile[None, :],
                     mask=(row[:, None] < rows) & (tile[None, :] < limits[:, None]),
                     other=-float("inf"))
    scores = tl.where(scores != scores, -float("inf"), scores)
    winner = tl.argmax(scores, axis=1)
    target_id = tl.load(ids + base + winner, mask=row < rows, other=0)
    draft_id = tl.load(draft + start + row + 1, mask=row + 1 < rows, other=-1)
    rejected = (row < rows - 1) & ((draft_id < 0) | (target_id != draft_id))
    end = tl.min(tl.where(rejected, row, rows - 1), axis=0)
    tl.store(sampled + request * OUT_STRIDE + row, target_id, mask=row <= end)
    tl.store(count + request, end + 1)


def verify(logits, draft_ids, steps, offsets=None):
    """Return accepted prefix plus target correction/bonus, without a host read."""
    rows, vocab = logits.shape
    requests = 1 if offsets is None else offsets.numel() - 1
    batched = requests > 1
    max_rows = steps + 1 if batched else rows
    draft_tiles, bonus_tiles = triton.cdiv(vocab, 8192), triton.cdiv(vocab, 1024)
    maxima = logits.new_empty((rows, bonus_tiles), dtype=torch.float32)
    ids = logits.new_empty((rows, bonus_tiles), dtype=torch.int32)
    sampled = draft_ids.new_empty((requests, steps + 1), dtype=torch.int64)
    count = draft_ids.new_empty((requests,), dtype=torch.int32)
    _local_kernel[((max_rows - 1) * draft_tiles + bonus_tiles, requests)](
        logits, maxima, ids, offsets, logits.stride(0), logits.stride(1), vocab, max_rows,
        batched, draft_tiles, bonus_tiles,
    )
    _accept_kernel[(requests,)](
        maxima, ids, draft_ids, sampled, count, offsets, max_rows, batched, steps + 1,
        draft_tiles, bonus_tiles, triton.next_power_of_2(max_rows), triton.next_power_of_2(bonus_tiles),
    )
    return sampled, count
