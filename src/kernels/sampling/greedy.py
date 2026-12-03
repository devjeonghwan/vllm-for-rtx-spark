"""Exact prefix verification for one greedy request on the V2 worker."""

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
def _local_kernel(logits, maxima, ids, row_stride, col_stride, vocab,
                  ROWS: tl.constexpr, DRAFT_TILES: tl.constexpr, BONUS_TILES: tl.constexpr):
    # Use the pinned verifier's tile sizes and first-index tie breaks, including
    # its separate bonus reduction. This also preserves its treatment of NaNs.
    pid = tl.program_id(0)
    start_bonus = (ROWS - 1) * DRAFT_TILES
    if pid < start_bonus:
        _tile_argmax(logits, maxima, ids, pid // DRAFT_TILES, pid % DRAFT_TILES,
                     row_stride, col_stride, vocab, BONUS_TILES, 8192)
    else:
        _tile_argmax(logits, maxima, ids, ROWS - 1, pid - start_bonus,
                     row_stride, col_stride, vocab, BONUS_TILES, 1024)


@triton.jit
def _accept_kernel(maxima, ids, draft, sampled, count, ROWS: tl.constexpr,
                   DRAFT_TILES: tl.constexpr, BONUS_TILES: tl.constexpr,
                   PAD_ROWS: tl.constexpr, PAD_TILES: tl.constexpr):
    row = tl.arange(0, PAD_ROWS)
    tile = tl.arange(0, PAD_TILES)
    limits = tl.where(row == ROWS - 1, BONUS_TILES, DRAFT_TILES)
    scores = tl.load(maxima + row[:, None] * BONUS_TILES + tile[None, :],
                     mask=(row[:, None] < ROWS) & (tile[None, :] < limits[:, None]),
                     other=-float("inf"))
    scores = tl.where(scores != scores, -float("inf"), scores)
    winner = tl.argmax(scores, axis=1)
    target_id = tl.load(ids + row * BONUS_TILES + winner, mask=row < ROWS, other=0)
    draft_id = tl.load(draft + row + 1, mask=row + 1 < ROWS, other=-1)
    rejected = (row < ROWS - 1) & ((draft_id < 0) | (target_id != draft_id))
    end = tl.min(tl.where(rejected, row, ROWS - 1), axis=0)
    tl.store(sampled + row, target_id, mask=row <= end)
    tl.store(count, end + 1)


def verify(logits, draft_ids, steps):
    """Return accepted prefix plus target correction/bonus, without a host read."""
    rows, vocab = logits.shape
    draft_tiles, bonus_tiles = triton.cdiv(vocab, 8192), triton.cdiv(vocab, 1024)
    maxima = logits.new_empty((rows, bonus_tiles), dtype=torch.float32)
    ids = logits.new_empty((rows, bonus_tiles), dtype=torch.int32)
    sampled = draft_ids.new_empty((1, steps + 1), dtype=torch.int64)
    count = draft_ids.new_empty((1,), dtype=torch.int32)
    _local_kernel[((rows - 1) * draft_tiles + bonus_tiles,)](
        logits, maxima, ids, logits.stride(0), logits.stride(1), vocab, rows, draft_tiles, bonus_tiles,
    )
    _accept_kernel[(1,)](maxima, ids, draft_ids, sampled, count, rows, draft_tiles, bonus_tiles,
                         triton.next_power_of_2(rows), triton.next_power_of_2(bonus_tiles))
    return sampled, count
