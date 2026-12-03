"""Count each typed, still-pending HTTP request once when selecting the proposer."""
from contextvars import ContextVar
from itertools import count

from .runtime.qwen_dual_cache import enabled


_scope = ContextVar("rtx_sampled_frontend_scope", default=None)
_ordinals = count(1)


class Scope:
    def __init__(self, pending):
        self.pending = pending
        self.ordinal = next(_ordinals)
        self.live = True
        self.submitted = False
        self.eligible = False

    def close(self):
        self.live = False
        self.pending.discard(self)


class Frontend:
    def __init__(self, app):
        self.app = app
        self.pending = set()

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"] not in ("/v1/completions", "/v1/chat/completions") or not enabled()):
            return await self.app(scope, receive, send)
        item = Scope(self.pending)
        token = _scope.set(item)
        async def receive_original():
            message = await receive()
            if message["type"] == "http.disconnect":
                item.close()
            return message
        try:
            return await self.app(scope, receive_original, send)
        finally:
            item.close()
            _scope.reset(token)


def enter_renderer(request):
    item = _scope.get()
    if item is None or not item.live or item.submitted:
        return
    # Real parsed OpenAI request after the serving layer's model check. If
    # temperature is omitted, model-specific defaults cannot cast an early vote.
    t = request.temperature
    item.eligible = not getattr(request, "use_beam_search", False)
    if item.eligible and t is not None and t > 0:
        item.pending.add(item)


def before_ipc(request):
    item = _scope.get()
    if item is None or not item.live:
        return
    # No await between counting and removing. The API worker's event loop is
    # the only mutator. A client cannot supply this private transport field.
    request.rtx_frontend_scope = 2*item.ordinal
    if item.submitted:
        return
    item.submitted = True
    if request.sampling_params is None or request.abort_immediately:
        item.pending.discard(item)
        return
    if request.sampling_params.temperature == 0:
        item.pending.discard(item)
    elif item.eligible:
        item.pending.add(item)
    request.rtx_frontend_scope += int(len(item.pending) >= 2)
    item.pending.discard(item)
