"""Select the next DFlash2 query width from complete 16-request target verdicts."""

from collections import deque


class DeepBatch:
    def __init__(self):
        self.cohort = frozenset()
        self.epoch = 0
        self.history = deque(maxlen=6)
        self.width = 3
        self.step = 0

    def choose(self, scheduled, requests, default):
        """Return the next physical width and the epoch of a full verification probe."""
        if default != 3 or len(scheduled) != 16:
            self.cohort = frozenset()
            return default, 0
        if any(
            requests[r].is_prefill_chunk or requests[r].sampling_params is None
            or requests[r].sampling_params.temperature != 0 or requests[r].use_structured_output
            for r in scheduled
        ):
            self.cohort = frozenset()
            return default, 0
        if self.cohort != scheduled.keys():
            self.cohort = frozenset(scheduled)
            self.epoch += 1
            self.history.clear()
            self.width = 3
            self.step = 0
        self.step += 1
        # Keep complete probes during initialization, every eighth step, and at K5.
        probe = len(self.history) < 4 or self.step % 8 == 0 or self.width == 5
        return self.width, self.epoch if probe else 0

    def observe(self, epoch, scheduled, third_accepted):
        # Async completions may arrive after the cohort left and re-entered.
        if (not epoch or epoch != self.epoch or self.cohort != scheduled.keys()
                or len(third_accepted) != 16):
            return
        self.history.append(sum(third_accepted))
        if len(self.history) >= 4:
            rate = sum(self.history) / (16 * len(self.history))
            if self.width == 3 and rate >= .46:
                self.width = 5
            elif self.width == 5 and rate <= .38:
                self.width = 3


def verified_widths(widths, requests, grammar):
    """Exclude grammar placeholders and rows the worker trimmed from probe feedback."""
    if grammar is None:
        return widths
    limits = grammar.num_acceptable_drafts
    valid = dict(zip(grammar.structured_output_request_ids,
                     limits if limits is not None else [0] * len(grammar.structured_output_request_ids),
                     strict=True))
    return [min(width, max(0, valid.get(r, width))) for r, width in zip(requests, widths, strict=True)]
