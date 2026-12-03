"""Predict the shared history of a rendered Qwen3.8 chat before a sibling arrives."""

# Vocab and template shipped with nvidia/Qwen3.8-Flash-Next-FP4-Local,
# revision b9ce18a6887e18c089fdea8509a33e63429a3300. Tool responses are
# serialized inside a user message. The engine already has these token IDs.
_START, _END, _NEWLINE = 248045, 248046, 198
_SYSTEM, _USER, _ASSISTANT = 8678, 846, 74455
_THINK, _END_THINK, _DOUBLE_NEWLINE = 248068, 248069, 271
_HEADER = (_END, _NEWLINE, _START, _ASSISTANT, _NEWLINE, _THINK)
_GENERATION = (
    (*_HEADER, _NEWLINE),
    (*_HEADER, _DOUBLE_NEWLINE, _END_THINK, _DOUBLE_NEWLINE),
)


def first_chat_boundary(token_ids, hash_unit):
    """Return a post-lookahead checkpoint inside the completed chat history.

    A changed final question or tool result can share the entire preceding
    history. Mark at most one position. All cache hits still require the
    ordinary vLLM hash chain and valid states for every cache group.
    """
    if hash_unit <= 0 or len(token_ids) < 2 or token_ids[0] != _START:
        return 0
    if token_ids[1] not in (_SYSTEM, _USER):
        return 0
    for suffix in _GENERATION:
        if tuple(token_ids[-len(suffix):]) == suffix:
            end = len(token_ids) - len(suffix)
            break
    else:
        return 0

    for i in range(end - 1, 1, -1):
        if token_ids[i] != _START:
            continue
        if (i + 2 >= end or token_ids[i + 1] != _USER
                or token_ids[i + 2] != _NEWLINE or token_ids[i - 2] != _END
                or token_ids[i - 1] != _NEWLINE):
            return 0
        # The DFlash target requires one matching hash unit beyond the state.
        return max(0, (i // hash_unit - 1) * hash_unit)
    return 0
