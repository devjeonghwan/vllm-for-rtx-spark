"""Count each typed, still-pending HTTP request once when selecting the proposer."""
from contextvars import ContextVar
from itertools import count
import re
from weakref import ref

from .runtime.qwen_dual_cache import enabled


_scope = ContextVar("rtx_sampled_frontend_scope", default=None)
_ordinals = count(1)


class Scope:
    def __init__(self, pending, parsed_pending):
        self.pending = pending
        self.parsed_pending = parsed_pending
        self.ordinal = next(_ordinals)
        self.live = True
        self.submitted = False
        self.eligible = False
        self.parsed = None
        self.standard_chat_template = False

    def close(self):
        self.live = False
        self.pending.discard(self)
        self.parsed_pending.discard(self)


class Frontend:
    def __init__(self, app):
        self.app = app
        self.pending = set()
        self.parsed_pending = set()

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"] not in ("/v1/completions", "/v1/chat/completions") or not enabled()):
            return await self.app(scope, receive, send)
        item = Scope(self.pending, self.parsed_pending)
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


def enter_renderer(request, *, standard_chat_template=False):
    item = _scope.get()
    if item is None or not item.live or item.submitted:
        return
    # Real parsed OpenAI request after the serving layer's model check. If
    # temperature is omitted, model-specific defaults cannot cast an early vote.
    t = request.temperature
    item.eligible = not getattr(request, "use_beam_search", False)
    item.parsed_pending.add(item)
    if item.eligible:
        # Keep no copy of the parsed body. Inspect a bounded prefix only when
        # another live HTTP request is already known at engine submission.
        try:
            item.parsed = ref(request)
        except TypeError:
            item.parsed = None
        item.standard_chat_template = standard_chat_template
    if item.eligible and t is not None and t > 0:
        item.pending.add(item)


def _text_prefix(item, parsed):
    if getattr(parsed, "truncate_prompt_tokens", None) is not None:
        return None
    prompt = getattr(parsed, "prompt", None)
    if type(prompt) is str and not getattr(parsed, "suffix", None):
        kind = "completion"
        start = prompt[:192]
    else:
        messages = getattr(parsed, "messages", None)
        if (not item.standard_chat_template or type(messages) is not list or not 1 <= len(messages) <= 8
                or getattr(parsed, "tools", None) or getattr(parsed, "chat_template", None) is not None
                or getattr(parsed, "documents", None)
                or (getattr(parsed, "chat_template_kwargs", None) or {}).keys() - {"enable_thinking"}):
            return None
        for m in messages:
            if (type(m) is not dict or len(m) != 2 or m.get("role") not in ("system", "user", "assistant")
                    or type(m.get("content")) is not str):
                return None
        first = messages[0]
        kind = first["role"]
        if kind not in ("system", "user"):
            return None
        start = first["content"][:192]
        if kind == "system" and len(start) < 192 and len(messages) >= 2 and messages[1]["role"] == "user":
            start += " " + messages[1]["content"][:191-len(start)]
    if not start.isascii():
        return None
    # Only compare completed words. Differences in spacing, punctuation,
    # case, or the end of our sample alone cannot exclude a shared prefix.
    words = tuple(m.group().lower() for m in re.finditer(r"[A-Za-z0-9]+", start) if m.end() < len(start))
    return kind, words


def _independent(item):
    if item not in item.pending or len(item.pending) < 2 or len(item.parsed_pending) > 16 or item.parsed is None:
        return False
    parsed = item.parsed()
    if parsed is None:
        return False
    salt = getattr(parsed, "cache_salt", None)
    own_prefix = None
    for other in item.parsed_pending:
        if other is item:
            continue
        peer = other.parsed() if other.parsed is not None else None
        if peer is None:
            return False
        peer_salt = getattr(peer, "cache_salt", None)
        if ((salt is None or type(salt) is str) and (peer_salt is None or type(peer_salt) is str)
                and (len(salt or "") != len(peer_salt or "") or (salt or "")[:64] != (peer_salt or "")[:64])):
            continue
        if own_prefix is None:
            own_prefix = _text_prefix(item, parsed)
        other_prefix = _text_prefix(other, peer)
        if not own_prefix or not other_prefix or own_prefix[0] != other_prefix[0]:
            return False
        if not any(a != b for a, b in zip(own_prefix[1], other_prefix[1])):
            return False
    return True


def before_ipc(request):
    item = _scope.get()
    if item is None or not item.live:
        return
    # No await between counting and removing. The API worker's event loop is
    # the only mutator. A client cannot supply this private transport field.
    request.rtx_frontend_scope = 2*item.ordinal
    request.rtx_independent_peers = False
    if item.submitted:
        return
    item.submitted = True
    if request.sampling_params is None or request.abort_immediately:
        item.pending.discard(item)
        item.parsed_pending.discard(item)
        return
    if request.sampling_params.temperature == 0:
        item.pending.discard(item)
    elif item.eligible:
        item.pending.add(item)
    request.rtx_frontend_scope += int(len(item.pending) >= 2)
    request.rtx_independent_peers = _independent(item)
    item.pending.discard(item)
    item.parsed_pending.discard(item)
