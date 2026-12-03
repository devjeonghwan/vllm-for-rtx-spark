"""Tokenize independent parts of a long Qwen prompt in a single Rust batch."""

from functools import lru_cache
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
from threading import BoundedSemaphore


_TOKENIZER_SHA = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
# Qwen3_5Tokenizer reconstructs the ByteLevel splitter with trim_offsets=True.
# Both serializations preserve token IDs and differ only in character offsets.
_COMPONENTS_SHA = {
    "190918a2ce70ce476bdea1147c1df9f092a7cd43de6353f2da9edb67d1bfca9f",
    "bc37e25f7feecbab1ee6c7e32cb3d88d8d19ea3384d13c4c24acd9fd8b715df4",
}
_LONG_PROMPT = 32_768
_SLOT = BoundedSemaphore(1)
# Start the next piece at a leading space belonging to the next word, or
# between two numbers which Qwen's pre-tokenizer splits into single digits.
_BOUNDARY = re.compile(r"(?<=[A-Za-z]) (?=[A-Za-z])|(?<=[0-9])(?=[0-9])")


def split_prompt(text):
    edges = [0]
    for part in range(1, 4):
        around = len(text) * part // 4
        cut = _BOUNDARY.search(text, around, min(around + 4096, len(text) - 1))
        if cut and cut.start() - edges[-1] >= 2048:
            edges.append(cut.start())
    edges.append(len(text))
    return [text[left:right] for left, right in zip(edges, edges[1:])]


@lru_cache(maxsize=4)
def _pinned(path, size, mtime_ns):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == _TOKENIZER_SHA


def _eligible_tokenizer(tokenizer, directory):
    if not any(cls.__name__ == "Qwen3_5Tokenizer" for cls in type(tokenizer).__mro__):
        return False
    path = Path(directory) / "tokenizer.json"
    try:
        stat = path.stat()
        if not _pinned(path, stat.st_size, stat.st_mtime_ns):
            return False
    except OSError:
        return False
    backend = tokenizer.backend_tokenizer
    if getattr(backend.model, "dropout", None) is not None:
        return False
    components = (backend.normalizer, backend.pre_tokenizer, backend.post_processor)
    if any(active is None for active in components):
        return False
    states = [json.loads(active.__getstate__()) for active in components]
    encoded = json.dumps(states, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() not in _COMPONENTS_SHA:
        return False
    # Hugging Face allows new tokens after reading the on-disk vocabulary.
    # A whole-token match or whitespace-stripping rule could cross a cut.
    added = tokenizer.added_tokens_decoder
    return len(added) == 33 and all(
        not (token.lstrip or token.rstrip or token.single_word or " " in token.content
             or re.search(r"[0-9]{2}", token.content))
        for token in added.values()
    )


def parallel_chat_ids(tokenizer, directory, kwargs):
    """Return ordinary chat IDs or let the caller use its standard HF path."""
    if (kwargs.get("tokenize") is not True or kwargs.get("return_dict") is not False
            or kwargs.get("tokenizer_kwargs") or kwargs.get("return_assistant_tokens_mask")
            or kwargs.get("return_tensors") is not None or kwargs.get("max_length") is not None
            or kwargs.get("padding", False) is not False or kwargs.get("truncation", False) is not False):
        return None
    messages = kwargs.get("conversation")
    if not isinstance(messages, list) or not all(
        isinstance(message, dict) and isinstance(message.get("content"), str) for message in messages
    ):
        return None
    if sum(len(message["content"]) for message in messages) < _LONG_PROMPT or not _SLOT.acquire(False):
        return None
    try:
        if not _eligible_tokenizer(tokenizer, directory):
            return None
        # Render exactly once even when a custom template uses the clock.
        text = tokenizer.apply_chat_template(**{**kwargs, "tokenize": False})
        parts = split_prompt(text) if len(text) >= _LONG_PROMPT else [text]
        outputs = tokenizer(parts, add_special_tokens=False, padding=False, truncation=False,
                            return_attention_mask=False, return_token_type_ids=False)
        return list(chain.from_iterable(outputs["input_ids"]))
    finally:
        _SLOT.release()
