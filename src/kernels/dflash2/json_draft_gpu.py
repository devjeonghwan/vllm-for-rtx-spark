"""Carry the JSON lexical state of committed tokens separately from the speculative walk."""
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _commit(states, transitions, idx, sampled, counts, row_stride: tl.constexpr,
            states_per_token: tl.constexpr, vocab_size: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(idx + row)
    if slot >= 0:
        state = tl.load(states + slot).to(tl.int32)
        count = tl.load(counts + row)
        for i in range(count):
            if state >= 0:
                token = tl.load(sampled + row * row_stride + i)
                state = tl.load(transitions + token.to(tl.int64) * states_per_token + state,
                                mask=(token >= 0) & (token < vocab_size), other=-1).to(tl.int32)
        tl.store(states + slot, state)


class JsonDraft:
    def __init__(self, config, slots, device):
        import xgrammar
        from vllm.tokenizers import cached_tokenizer_from_config
        from .json_draft_lex import token_transitions

        tokenizer = cached_tokenizer_from_config(config.model_config)
        size = config.model_config.get_vocab_size()
        info = xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=size)
        self.cpu = token_transitions(info.decoded_vocab, tokenizer.all_special_ids)
        if self.cpu.shape[0] != size:
            raise ValueError("Unexpected JSON draft tokenizer vocabulary")
        self.table = torch.from_numpy(self.cpu).to(device)
        self.states = torch.full((slots,), -1, device=device, dtype=torch.int32)
        self.eligible_slots = set()
        self.disabled_slots = set(range(slots))

    def add(self, slot, request):
        state = -1
        self.eligible_slots.discard(slot)
        params = request.sampling_params
        constraint = getattr(params, "structured_outputs", None)
        if constraint and (constraint.json is not None or constraint.json_object):
            state = 0
            # Re-added requests after preemption can contain committed output.
            prefill = request.prefill_token_ids or ()
            for token in prefill[request.prompt_len:]:
                state = int(self.cpu[token, state]) if 0 <= token < len(self.cpu) else -1
                if state < 0:
                    break
            if state >= 0:
                self.eligible_slots.add(slot)
        # A committed token cannot advance a disabled lexical state. A reused
        # slot can still hold a prior JSON request's state after remove().
        if state == -1 and slot in self.disabled_slots:
            return
        self.states[slot].fill_(state)
        if state == -1:
            self.disabled_slots.add(slot)
        else:
            self.disabled_slots.discard(slot)

    def remove(self, slot):
        # add() always initializes a newly assigned slot before the first query.
        self.eligible_slots.discard(slot)

    def commit(self, slots, tokens, counts):
        if self.eligible_slots:
            assert tokens.ndim == 2 and tokens.stride(1) == 1
            _commit[(slots.numel(),)](self.states, self.table, slots, tokens, counts,
                                      tokens.stride(0), self.table.shape[1], self.table.shape[0], num_warps=1)
