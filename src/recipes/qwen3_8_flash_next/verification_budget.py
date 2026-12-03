"""Choose a single request's verification width from observed target verdicts."""

from math import isfinite


def parse_costs(values):
    """Return (draft width, measured microseconds per decode round) pairs."""
    if not values:
        return ()
    costs = {}
    for key, cost in values.items():
        width = int(key)
        if (str(width) != str(key) or not 1 <= width <= 7 or width in costs
                or type(cost) not in (int, float) or not isfinite(cost) or cost <= 0):
            raise ValueError("dflash2_verify_cost_us needs distinct widths 1..7 and positive finite costs")
        costs[width] = cost
    if len(costs) < 2 or 7 not in costs:
        raise ValueError("dflash2_verify_cost_us requires the full width 7 and at least one shorter width")
    return tuple(sorted(costs.items()))


class VerificationBudget:
    """Estimate unconditional survival for each position actually verified.

    A short round gives no evidence about positions beyond its end. Periodic
    full-width rounds allow a request to return to deeper speculation when the
    generated text changes. The scheduler owns one instance per request.
    """

    def __init__(self):
        self.survival = [0.5] * 7
        self.rounds = 0
        self.last_full = 0

    def observe(self, width, accepted):
        if not 1 <= width <= 7 or not 0 <= accepted <= width:
            return
        self.rounds += 1
        if width == 7:
            self.last_full = self.rounds
        # Discount older text gradually, with a running mean at cold start.
        gain = 1.0 / min(self.rounds, 12)
        for position in range(width):
            self.survival[position] += gain * ((position < accepted) - self.survival[position])

    def choose(self, costs):
        if self.rounds < 4 or self.rounds - self.last_full >= 12:
            return 7
        # Censoring can make late positions appear more likely than early
        # ones. A prefix cannot survive a position it never reached.
        emitted = [1.0]
        previous = 1.0
        for probability in self.survival:
            previous = min(previous, probability)
            emitted.append(emitted[-1] + previous)
        return max(costs, key=lambda pair: (emitted[pair[0]] / pair[1], pair[0]))[0]

    def observe_query(self, physical, verified, accepted):
        """Only verified positions give evidence about sampled draft acceptance."""
        if 0 <= accepted <= verified <= physical and verified and physical in (3, 7):
            self.observe(verified, accepted)
            if physical == 7:
                self.last_full = self.rounds


def choose_sampled_query(request, costs):
    if (request.sampling_params is None or request.sampling_params.temperature <= 0
            or request.is_prefill_chunk):
        return 7
    state = getattr(request, "_dflash_sampled_query", None)
    if state is None:
        state = request._dflash_sampled_query = VerificationBudget()
    return state.choose(costs)
