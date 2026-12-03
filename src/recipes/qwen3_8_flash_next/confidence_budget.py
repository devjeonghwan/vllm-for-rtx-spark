"""Price the current DFlash2 proposal before preparing CPU-owned GDN metadata."""

import numpy as np

from .verification_budget import parse_costs
from .dflash_query import selector_width


def selector_confidence(scores):
    """Return the probability of the greedy choice at each realized selector step."""
    with np.errstate(invalid="ignore"):
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return 1.0 / weights.sum(axis=1)


def budget_for_scores(confidence, offset, costs):
    # Use the pinned vLLM estimator's cold-start slope, then adapt its intercept
    # using only positions the target actually reached in this request.
    p = np.clip(confidence, 1e-6, 1.0 - 1e-6)
    calibrated = 1.0 / (1.0 + np.exp(-(0.5 * np.log(p / (1.0 - p)) + offset)))
    emitted = 1.0 + np.cumsum(np.cumprod(calibrated))
    width = max(costs, key=lambda item: (emitted[item[0] - 1] / item[1], item[0]))[0]
    return width, calibrated


class DraftConfidenceBudget:
    def __init__(self, config):
        import torch

        spec = config.speculative_config
        selector = spec.draft_model_config.hf_config.dflash_config
        costs = config.additional_config["rtx_spark"]["dflash2_verify_cost_us"]
        self.costs = parse_costs(costs)
        width = selector_width(config, selector, "selector_top_k")
        self.scores = torch.empty((7, width), dtype=torch.float32, pin_memory=True)
        self.count = torch.empty(1, dtype=torch.int32, pin_memory=True)
        self.ready = torch.cuda.Event()
        self.eligible = set()
        self.reset()

    def reset(self, request=None):
        self.active = request
        self.pending = None
        self.previous = None
        self.measured = 0
        self.offset = -0.2

    def remove(self, request):
        self.eligible.discard(request)
        if request == self.active:
            self.reset()

    def add(self, request):
        params = request.sampling_params
        if params is not None and params.temperature == 0 and params.structured_outputs is None:
            self.eligible.add(request.req_id)

    def record(self, batch, scores, sampled):
        if batch.num_reqs != 1 or batch.req_ids[0] not in self.eligible:
            self.reset()
            return
        request = batch.req_ids[0]
        if self.active != request:
            self.reset(request)
        widths = batch.num_draft_tokens_per_req
        self.measured = int(widths[0]) if widths is not None else 0
        self.pending = request
        self.scores.copy_(scores[0], non_blocking=True)
        self.count.copy_(sampled[:1], non_blocking=True)
        self.ready.record()

    def trim(self, output):
        request = self.pending
        self.pending = None
        reserved = output.scheduled_spec_decode_tokens.get(request, ())
        if (not reserved or len(output.num_scheduled_tokens) != 1
                or output.has_structured_output_requests or request not in output.num_scheduled_tokens):
            self.reset()
            return
        # GDN plans by host offsets. Finish the tiny D2H copy before changing
        # the reservation, so target attention and recurrent state see one shape.
        self.ready.synchronize()
        if self.previous is not None and self.measured:
            accepted = max(0, min(self.measured, int(self.count[0]) - 1))
            reached = min(self.measured, accepted + 1)
            error = accepted - self.previous[:reached].sum()
            self.offset = float(np.clip(self.offset + 0.15 * error, -3.0, 3.0))
        confidence = selector_confidence(self.scores.numpy())
        if not np.all(np.isfinite(confidence)):
            self.previous = None
            return
        width, self.previous = budget_for_scores(confidence, self.offset, self.costs)
        if width < len(reserved):
            removed = len(reserved) - width
            output.scheduled_spec_decode_tokens[request] = reserved[:width]
            output.num_scheduled_tokens[request] -= removed
            output.total_num_scheduled_tokens -= removed
