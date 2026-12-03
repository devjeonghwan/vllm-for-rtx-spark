"""Retain accepted FP32 RecoverSSM updates until the next verification can consume them."""

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _plan_updates(
    src, src_stride, lens, final, boundary, metadata, prior_pages, next_pages,
    append_offsets, eager_lens, materialize, rows, MAX_ROWS: tl.constexpr,
    APPEND: tl.constexpr,
):
    row = tl.program_id(0)
    page = tl.load(src + row * src_stride)
    count = tl.load(lens + row)
    dest = tl.load(final + row)
    intermediate = tl.load(boundary + row)
    # An in-place update may stay virtual only while this request owns the
    # entire page. Even a read-only second owner could observe an old value.
    indices = tl.arange(0, MAX_ROWS)
    others = (indices < rows) & (indices != row)
    active = tl.load(lens + indices, others, 0) > 0
    reads = tl.load(src + indices * src_stride, others, 0)
    writes = tl.load(final + indices, others & active, 0)
    boundaries = tl.load(boundary + indices, others & active, 0)
    alias = tl.sum(((reads == page) | (writes == page) | (boundaries == page)).to(tl.int32), 0)
    keep = (page > 0) & (alias == 0) & (
        (count == 0) | ((dest == page) & ((intermediate <= 0) | (intermediate == page)))
    )
    previous_count = 0
    if APPEND:
        prior = tl.load(prior_pages + row)
        if prior > 0 and keep and prior == page:
            previous_count = tl.load(metadata + page) & 255
        tl.store(materialize + row, (prior > 0) & ((prior != page) | ~keep))
    tl.store(append_offsets + row, tl.where(keep, previous_count, -1))
    tl.store(next_pages + row, tl.where(keep, page, 0))
    tl.store(eager_lens + row, tl.where(keep, 0, count))


@triton.jit
def _append_records(
    replay_addrs, replay_block_strides, history, offsets, pages, lens, metadata,
    replay_head, replay_pos, replay_dim, hist_layer, hist_row, hist_head, hist_pos,
    HEADS: tl.constexpr, WIDTH: tl.constexpr, CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr, CHECKPOINT: tl.constexpr,
):
    tile, row, layer = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    page = tl.load(pages + row)
    start = tl.load(offsets + row)
    if page <= 0 or start < 0:
        return
    count = tl.load(lens + row)
    if layer == 0 and tile == 0:
        flag = (1 << 24) if CHECKPOINT else 0
        tl.store(metadata + page, flag | ((row + 1) << 8) | (start + count))
    off = tile * BLOCK + tl.arange(0, BLOCK)
    head = off // (CAPACITY * WIDTH)
    pos = off // WIDTH % CAPACITY
    dim = off % WIDTH
    valid = (head < HEADS) & (pos < count)
    src = tl.load(replay_addrs + layer).to(tl.pointer_type(tl.float32))
    src += page.to(tl.int64) * tl.load(replay_block_strides + layer)
    value = tl.load(src + head * replay_head + pos * replay_pos + dim * replay_dim, valid, 0.)
    dest = history + layer * hist_layer + (row + 1) * hist_row + head * hist_head
    tl.store(dest + (start + pos) * hist_pos + dim, value, valid)


@triton.jit
def _materialize_records(
    checkpoints, block_strides, pages, metadata, history, selected,
    state_head, state_v, state_k, hist_layer, hist_row, hist_head, hist_pos,
    HEADS: tl.constexpr, V: tl.constexpr, K: tl.constexpr, BV: tl.constexpr,
    ONLY_SELECTED: tl.constexpr,
):
    tile, row, layer_head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if ONLY_SELECTED:
        if not tl.load(selected + row):
            return
    page = tl.load(pages + row)
    if page <= 0:
        return
    packed = tl.load(metadata + page)
    count = packed & 255
    if count == 0:
        return
    slot = (packed >> 8) & 65535
    layer, head = layer_head // HEADS, layer_head % HEADS
    vs = tile * BV + tl.arange(0, BV)
    ks = tl.arange(0, K)
    state_ptr = tl.load(checkpoints + layer).to(tl.pointer_type(tl.float32))
    state_ptr += page.to(tl.int64) * tl.load(block_strides + layer) + head * state_head
    state_ptr += vs[:, None] * state_v + ks[None, :] * state_k
    state = tl.load(state_ptr)
    start = history + layer * hist_layer + slot * hist_row + head * hist_head
    for t in range(count):
        record = start + t * hist_pos
        corr = tl.load(record + vs)
        key = tl.load(record + V + ks)
        decay = tl.load(record + V + K)
        state = tl.fma(corr[:, None], key[None, :], state * decay)
    tl.store(state_ptr, state)


class GDNReplayGroup:
    """Two verifies share one durable state write per unchanged private page."""

    def __init__(self, context, layers):
        self.context = context
        state, replay = context.checkpoints[0], context.replays[0]
        pages, heads, cap, width = replay.shape
        max_rows = context.commit_lens.numel()
        if state.dtype != torch.float32 or state.shape[-2:] != (128, 128):
            raise ValueError("Deferred GDN requires the FP32 128×128 Qwen recurrent state")
        if max_rows >= 65535 or cap * 2 >= 256:
            raise ValueError("Deferred GDN row count or replay capacity exceeds the metadata encoding")
        self.metadata = torch.zeros(pages, device=state.device, dtype=torch.int32)
        self.history = replay.new_empty((len(layers), max_rows + 1, heads, cap * 2, width))
        self.prior_pages = torch.empty_like(context.commit_lens)
        self.next_pages = torch.empty_like(context.commit_lens)
        self.append_offsets = torch.empty_like(context.commit_lens)
        self.eager_lens = torch.empty_like(context.commit_lens)
        self.selected = torch.empty_like(context.commit_lens, dtype=torch.bool)
        self.phase = 0
        self.rows = 0
        for index, layer in enumerate(layers):
            layer._rtx_gdn_log = (self.metadata, self.history[index])

    def _materialize(self, selected_only):
        ctx = self.context
        ref = ctx.checkpoints[0]
        _, heads, v, k = ref.shape
        _materialize_records[(v // 16, self.rows, len(ctx.checkpoints) * heads)](
            ctx.state_base_addrs, ctx.state_block_strides, self.prior_pages, self.metadata,
            self.history, self.selected, *ref.stride()[1:], *self.history.stride()[:4],
            HEADS=heads, V=v, K=k, BV=16, ONLY_SELECTED=selected_only,
            num_warps=4, num_stages=2,
        )

    def stage(self, slots):
        ctx = self.context
        replay = ctx.replays[0]
        _, heads, capacity, width = replay.shape
        rows = slots.numel()
        if self.phase == 2 or (self.phase and self.rows != rows):
            raise RuntimeError("GDN accepted-state log crossed an unflushed batch transition")
        _plan_updates[(rows,)](
            slots, slots.stride(0), ctx.commit_lens, ctx.final_state_indices,
            ctx.boundary_state_indices, self.metadata, self.prior_pages, self.next_pages,
            self.append_offsets, self.eager_lens, self.selected, rows,
            MAX_ROWS=triton.next_power_of_2(rows), APPEND=self.phase == 1, num_warps=1,
        )
        if self.phase:
            self._materialize(selected_only=True)
        self.metadata.zero_()
        _append_records[(triton.cdiv(heads * capacity * width, 256), rows, len(ctx.replays))](
            ctx.replay_base_addrs, ctx.replay_block_strides, self.history, self.append_offsets,
            self.next_pages, ctx.commit_lens, self.metadata, *replay.stride()[1:],
            *self.history.stride()[:4], HEADS=heads, WIDTH=width, CAPACITY=capacity,
            BLOCK=256, CHECKPOINT=self.phase == 1, num_warps=4,
        )
        self.prior_pages, self.next_pages = self.next_pages, self.prior_pages
        self.rows = rows
        self.phase += 1
        return self.eager_lens

    def flush(self):
        if self.phase:
            self._materialize(selected_only=False)
            self.clear()

    def clear(self):
        self.metadata.zero_()
        self.phase = 0
        self.rows = 0


class GDNReplayPipeline:
    """Flush accepted updates before any other consumer can observe or reuse a page."""

    def __init__(self):
        self.groups = []
        self.block_size = None
        self.requests = frozenset()
        self.eligible = False
        self.started = False

    @classmethod
    def install(cls, config):
        spec = config.speculative_config
        hf = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
        architectures = getattr(hf, "architectures", ()) or ()
        supported = spec and (
            (spec.method == "mtp" and "Qwen4ExpMTP" in architectures)
            or (spec.method == "dflash" and "DFlash2DraftModel" in architectures)
        )
        parallel = config.parallel_config
        if (not supported or not config.use_v2_model_runner or not config.cache_config.use_replayssm
                or config.cache_config.mamba_cache_mode != "align" or config.kv_transfer_config
                or config.ec_transfer_config or config.model_config.enable_sleep_mode
                or parallel.use_ubatching or any(getattr(parallel, name) != 1 for name in (
                    "pipeline_parallel_size", "data_parallel_size", "tensor_parallel_size",
                    "prefill_context_parallel_size", "decode_context_parallel_size"))):
            raise ValueError("Deferred GDN requires a local V2 Qwen MTP or DFlash2 ReplaySSM worker with aligned pages")
        return cls()

    def bind(self, groups):
        from vllm.v1.attention.backends.gdn_recoverssm import GDNRecoverSSMMetadataBuilder

        for group_list in groups:
            for group in group_list:
                for builder in group.metadata_builders:
                    if isinstance(builder, GDNRecoverSSMMetadataBuilder):
                        builder._rtx_gdn_pipeline = self

    def add_group(self, ctx, layers, block_size):
        self.block_size = min(block_size, self.block_size or block_size)
        group = GDNReplayGroup(ctx, layers)
        self.groups.append(group)
        return group

    def flush(self):
        for group in self.groups:
            group.flush()
        self.requests = frozenset()
        self.eligible = False

    def begin(self, output, dummy):
        self.eligible = False
        if not self.requests:
            return
        cached = output.scheduled_cached_reqs
        if (dummy or self.requests != output.num_scheduled_tokens.keys() or output.scheduled_new_reqs
                or output.finished_req_ids or output.preempted_req_ids or cached.resumed_req_ids
                or output.new_block_ids_to_zero or output.kv_cache_block_copies
                or any(blocks and any(blocks) for blocks in cached.new_block_ids)):
            self.flush()

    def prepare(self, batch):
        n = batch.num_reqs
        if (self.block_size is None or n < 8 or batch.num_reqs_after_padding != n
                or batch.is_prefilling_np[:n].any() or int(batch.seq_lens_cpu_upper_bound[:n].max())
                + (batch.max_query_len or int(batch.num_scheduled_tokens[:n].max())) >= self.block_size):
            self.flush()
            return
        requests = frozenset(batch.req_ids)
        if self.requests and requests != self.requests:
            self.flush()
        self.requests = requests
        self.eligible = True
        if not self.started:
            logger.info("Enabled FP32 GDN accepted-state log for %d concurrent decodes", n)
            self.started = True

    def after_forward(self):
        for group in self.groups:
            if group.phase == 2:
                group.clear()
