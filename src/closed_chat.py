"""Choose the completed-message checkpoint for a chat with observed append history."""
from array import array
from collections import deque
from hashlib import sha256

from .chat_boundary import _GENERATION
from .runtime.qwen_dual_cache import enabled


def _completed_key(request, position, unit):
    # vLLM salts the chain's first block. The aligned prefix hash and at
    # most one block of remaining token IDs identify an exact message end.
    full, tail = divmod(position, unit)
    key = sha256(request.block_hashes[full - 1])
    if tail:
        key.update(array("I", request.prompt_token_ids[position - tail:position]).tobytes())
    return key.digest()


def choose(history, request, unit, page_size, user_boundary, candidate):
    if not enabled() or not user_boundary:
        return candidate
    tokens = request.prompt_token_ids
    suffix = next((s for s in _GENERATION if tuple(tokens[-len(s):]) == s), None)
    if suffix is None:
        return candidate
    n = len(tokens)
    # The generation template starts with the final user's <|im_end|>.
    end = n - len(suffix) + 1
    if end < unit or len(request.block_hashes) < n // unit:
        return candidate
    records = getattr(history, "_closed_chat_recent", None)
    if records is None:
        history._closed_chat_recent = records = deque(maxlen=history.recent.maxlen)
    # user_boundary is the post-EAGLE hit. The next complete hash proves
    # the stable history just before this final user/tool message.
    user_hash_index = user_boundary // unit
    prior = None
    for record in reversed(records):
        index, key, _, _ = record
        if (index < len(request.block_hashes)
                and (prior is None or index > prior[0]) and request.block_hashes[index] == key):
            prior = record
    appended = bool(prior and prior[2] < end and _completed_key(request, prior[2], unit) == prior[3])
    records.append((user_hash_index, request.block_hashes[user_hash_index], end,
                    _completed_key(request, end, unit)))
    if not appended or n // unit * unit <= n - 1:
        return candidate
    # An exact resend matches the whole last hash. A continuation can
    # retokenize the trailing generation delimiter and invalidate it.
    completed = (end // unit - 1) * unit
    floor = (n - 1) // page_size * page_size
    # The existing producer can already write any candidate inside its
    # final physical page. Preserve that position even after repeated
    # appends: the next request may replace the last message.
    if candidate > floor or completed <= floor:
        return candidate
    return completed
