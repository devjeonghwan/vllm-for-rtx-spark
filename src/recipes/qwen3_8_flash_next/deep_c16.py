"""Select DFlash2 query widths from completed greedy target verifications."""

from collections import deque
from statistics import median
from time import perf_counter_ns


class SmallBatch:
    """Estimate emitted tokens per millisecond at the two native draft widths."""

    def __init__(self):
        self.costs = {n: {k: deque(maxlen=48) for k in (3, 7)} for n in range(2, 8)}
        self.cohort = frozenset()
        self.epoch = 0

    def choose(self, scheduled, requests, default):
        if not scheduled:
            return None
        if (default != 7 or len(scheduled) not in self.costs
                or any(requests[r].is_prefill_chunk or requests[r].use_structured_output
                       or requests[r].sampling_params is None or requests[r].sampling_params.temperature != 0
                       for r in scheduled)):
            self.cohort = frozenset()
            return None
        if self.cohort != scheduled.keys():
            self.cohort = frozenset(scheduled)
            self.epoch += 1
            self.width = 7
            self.emitted = {k: deque(maxlen=16) for k in (3, 7)}
            self.truncated = deque(maxlen=16)
            self.last = None
            self.consecutive = 0
        return self.width, self.epoch

    def observe(self, epoch, scheduled, verdicts):
        if epoch != self.epoch or not self.cohort or self.cohort != scheduled.keys():
            return
        if len(verdicts) != len(self.cohort) or len({k for k, _ in verdicts}) != 1:
            self.last = None
            return
        width = verdicts[0][0]
        size = len(verdicts)
        self.emitted[width].append(sum(n for _, n in verdicts) / size)
        if width == 7:
            self.truncated.append(sum(min(n, 4) for _, n in verdicts) / size)
        now = perf_counter_ns()
        previous, self.last = self.last, (now, width)
        if previous is None or previous[1] != width:
            return
        elapsed = (now - previous[0]) / 1e6
        if not 1 <= elapsed <= 1000:
            return
        costs = self.costs[size]
        costs[width].append(elapsed)
        if width != self.width:
            return
        self.consecutive += 1
        if self.consecutive < 3 or not self.truncated:
            return
        if not costs[3] or not costs[7]:
            next_width = 3 if width == 7 else 7
        elif width == 3 and self.consecutive >= 24:
            next_width = 7  # Reobserve the tail that K3 cannot verify.
        else:
            # K7 also gives a truncation estimate for K3. The shorter physical
            # draft can propose different tokens, so blend its actual verdicts.
            short = self.emitted[3]
            short_mean = (sum(short) + 3 * sum(self.truncated) / len(self.truncated)) / (len(short) + 3)
            long = self.emitted[7]
            rates = {3: short_mean / median(costs[3]), 7: (sum(long) / len(long)) / median(costs[7])}
            next_width = 3 if width == 7 else 7
            if rates[next_width] <= rates[width] * 1.025:
                return
        self.width = next_width
        self.consecutive = 0


class DeepBatch:
    def __init__(self, *, adaptive_batches=False, deep_c16=True):
        self.small = SmallBatch() if adaptive_batches else None
        self.deep_c16 = deep_c16
        self.cohort = frozenset()
        self.epoch = 0
        self.history = deque(maxlen=6)
        self.width = 3
        self.step = 0

    def choose(self, scheduled, requests, default):
        """Return the next physical width and the epoch of a full verification probe."""
        if self.small is not None:
            small = self.small.choose(scheduled, requests, default)
            if small is not None:
                self.cohort = frozenset()
                return small
        if not self.deep_c16 or default != 3 or len(scheduled) != 16:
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
