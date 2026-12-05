"""Output budgets for the Flash-Next target with an external DFlash2 draft."""


def dflash2_context_limit(model_config, speculative_config) -> int | None:
    if speculative_config is None or speculative_config.method != "dflash":
        return None
    if tuple(model_config.architectures or ()) != ("Qwen4ExpForConditionalGeneration",):
        return None
    draft = speculative_config.draft_model_config
    if draft is None or tuple(draft.architectures or ()) != ("DFlash2DraftModel",):
        return None
    draft_context = min(int(draft.max_model_len), int(draft.hf_config.max_position_embeddings))
    # The drafter queries the bonus token and every speculative position.
    lookahead = 1 + int(speculative_config.num_speculative_tokens)
    return min(int(model_config.max_model_len), draft_context - lookahead)


def apply_dflash2_limit(
    context_limit: int | None, prompt_len: int, max_tokens: int, *, automatic: bool
) -> int:
    if context_limit is None:
        return max_tokens
    remaining = context_limit - prompt_len
    if remaining > 0 and (automatic or max_tokens <= remaining):
        return min(max_tokens, remaining)

    from vllm.exceptions import VLLMValidationError

    if remaining <= 0:
        raise VLLMValidationError(
            f"The {prompt_len}-token prompt leaves no room for output in the "
            f"{context_limit}-token DFlash2 context after reserving draft positions. "
            "Shorten the prompt."
        )
    raise VLLMValidationError(
        f"DFlash2 allows at most {remaining} output tokens for this {prompt_len}-token "
        f"prompt after reserving draft positions, but max_tokens={max_tokens}.",
        parameter="max_tokens", value=max_tokens,
    )
