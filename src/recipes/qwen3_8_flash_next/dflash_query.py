"""Physical DFlash2 query widths for a single worker with a shared draft KV cache."""

from contextvars import ContextVar
from copy import copy


# Torch can compile the model with its trained block size as a constant. The
# opaque convolution operator reads this override when issuing its Triton
# launch, so each captured graph contains the same span as its attention rows.
convolution_width = ContextVar("dflash2_convolution_width", default=None)


def selector_width(config, checkpoint, key):
    """Read the same frontier size at model construction and sampler allocation."""
    default = int(checkpoint[key])
    options = (config.additional_config or {}).get("rtx_spark", {})
    if key != "selector_top_k" or "dflash2_selector_top_k" not in options:
        return default
    width = options["dflash2_selector_top_k"]
    if type(width) is not int or width not in (16, 32):
        raise ValueError("dflash2_selector_top_k must be 16 or 32")
    return width


def previous_query_widths(slots, batch):
    widths = []
    for req_id, idx in zip(batch.req_ids, batch.idx_mapping_np[:len(batch.req_ids)], strict=True):
        saved = slots[idx] if idx >= 0 else None
        widths.append(saved[1] if saved is not None and saved[0] == req_id else 0)
    return widths


def record_query_width(slots, batch, width):
    for req_id, idx in zip(batch.req_ids, batch.idx_mapping_np[:len(batch.req_ids)], strict=True):
        if idx >= 0:
            slots[idx] = (req_id, width)


def init_short_graphs(owner):
    from vllm.config.compilation import CUDAGraphMode

    manager = owner.query_cudagraph_manager
    owner._short_query_manager = None
    if not owner._native_batch_queries or manager.cudagraph_mode == CUDAGraphMode.NONE:
        if getattr(owner, "_adaptive_greedy_batches", False):
            raise ValueError("dflash2_adaptive_greedy_batches requires native DFlash2 decode graphs")
        return
    batches = range(1, owner.max_num_reqs + 1)
    widths = {b: owner._draft_tail_active_steps(b) for b in batches}
    if (owner._speculator_name != "DFlash2" or owner.num_speculative_steps != 7
            or not owner._scheduled_tail or widths[1] != 7 or set(widths.values()) != {3, 7}
            or getattr(owner, "verification_width", 7) != 7 or owner.draft_watermarker is not None):
        raise ValueError("dflash2_native_batch_queries requires a single-GPU DFlash2 7/3 schedule "
                         "with a seven-position single-request query and dflash2_scheduled_tail")
    short = type(manager)(owner.vllm_config, owner.device, manager.cudagraph_mode, decode_query_len=4)
    captures = [(manager, 7), (short, 3)]
    owner._deep_query_manager = None
    if getattr(owner, "_deep_c16", False):
        owner._deep_query_manager = type(manager)(owner.vllm_config, owner.device,
                                                   manager.cudagraph_mode, decode_query_len=6)
        captures.append((owner._deep_query_manager, 5))
    for graphs, width in captures:
        requests = {b for b in batches if widths[b] == width}
        if width == 5:
            requests = {16}
        if width == 3 and getattr(owner, "_sampled_c1_query", False):
            requests.add(1)
        if width == 3 and getattr(owner, "_adaptive_greedy_batches", False):
            requests.update(range(2, 8))
        mode = CUDAGraphMode.FULL
        retained = [d for d in graphs._capture_descs[mode] if d.num_reqs in requests
                    and d.uniform_token_count == width + 1 and d.num_tokens == d.num_reqs * (width + 1)]
        if {d.num_reqs for d in retained} != requests:
            raise ValueError(f"Missing exact DFlash2 query graph sizes for width {width}")
        keep = set(retained)
        graphs._capture_descs[mode] = retained
        graphs._candidates = {key: [d for d in candidates if d in keep]
                              for key, candidates in graphs._candidates.items()}
    owner._short_query_manager = short


def short_query(owner, width=3):
    # Only the immutable query geometry and graph lookup differ. In particular
    # the target reads the same seven-column tokens and realized-q cache, while
    # the input-preparation kernel packs the three live sample rows contiguously.
    view = copy(owner)
    view.num_speculative_steps = width
    view.num_query_per_req = width + 1
    view.query_cudagraph_manager = owner._short_query_manager if width == 3 else owner._deep_query_manager
    view._draft_tail_lookup = ()
    view._short_query_manager = None
    return view


def single_query_graphs(owner, base):
    """Mirror only the existing exact single-request graph for this physical width."""
    from vllm.config.compilation import CUDAGraphMode

    if base is None:
        return None
    mode = CUDAGraphMode.FULL
    width = base.decode_query_len
    keep = [
        desc for desc in base._capture_descs.get(mode, ())
        if desc.num_reqs == 1 and desc.num_tokens == desc.uniform_token_count == width
        and desc.num_active_loras == 0
    ]
    if not keep:
        return None
    if len(keep) != 1:
        raise ValueError("Expected a single exact DFlash2 decode graph with no adapters")
    graphs = type(base)(owner.vllm_config, owner.device, base.cudagraph_mode, decode_query_len=width)
    graphs._capture_descs = {mode: keep}
    graphs._candidates = {
        key: [desc for desc in candidates if desc in keep]
        for key, candidates in base._candidates.items()
    }
    return graphs


def sampled_head_query(owner, query, batch, temperatures):
    """Select the original head for a sampled C1 decode using the worker's current request slot."""
    if batch.num_reqs != 1 or batch.has_prefill:
        return query
    slot = batch.idx_mapping_np[0]
    if not (0 <= slot < len(temperatures) and temperatures[slot] > 0):
        return query
    # A shallow view shares all KV, tokens and realized proposal probabilities.
    # Keep the head and its graph on the same view for both replay and eager fallback.
    view = copy(query) if query is owner else query
    view._use_original_head = True
    view.query_cudagraph_manager = (
        owner._sampled_long_graphs if query is owner else owner._sampled_short_graphs
    )
    return view
