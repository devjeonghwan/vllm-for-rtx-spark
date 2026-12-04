"""Score DFlash2 proposals with a shared low-rank projection and original BF16 vocabulary rows."""

import logging
import torch

from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import apply_fp8_marlin_linear
from vllm.triton_utils import triton

from ...recipes.qwen3_8_flash_next.helpers.mbx_draft_head2 import _cand_logits_dense_kernel

log = logging.getLogger("vllm.rtx_spark")
_SHORTLIST = {3: 512, 7: 4096}


class SharedHead:
    def __init__(self, head):
        self.head = head

    def compute(self, hidden, top_k):
        candidates = _SHORTLIST.get(hidden.shape[0]) if hidden.ndim == 2 else None
        head = self.head
        if (candidates is None or top_k != 32 or hidden.dtype != torch.bfloat16
                or hidden.shape[1] != head.H or hidden.device != head.W.device):
            return None
        hidden = hidden.contiguous()
        scorer = head.scorer
        projected = hidden @ head.P
        scores = apply_fp8_marlin_linear(projected, scorer.weight, scorer.weight_scale,
                                        None, head.V, head.r, None)
        ids = scores.topk(candidates, sorted=False).indices.to(torch.int32).contiguous()
        logits = torch.empty_like(ids, dtype=torch.float32)
        block_columns = 32
        _cand_logits_dense_kernel[(hidden.shape[0], triton.cdiv(candidates, block_columns))](
            hidden, ids, head.W, logits, candidates, hidden.stride(0), ids.stride(0),
            head.W.stride(0), logits.stride(0), H=head.H, BLOCK_C=block_columns, BLOCK_H=128,
        )
        values, selected = logits.to(hidden.dtype).topk(top_k)
        return ids.gather(1, selected).long().contiguous(), values.float().contiguous()


def attach(dflash, native):
    model = dflash.model
    head = getattr(native.model, "_mbx_head2", None)
    processor = getattr(model, "candidate_logits_processor", None)
    if (head is None or head.fmt != "dense" or head.fp4 or head.r != 256
            or head.W.dtype != torch.bfloat16 or head.H != 2560 or head.V != 248320
            or head.W.data_ptr() != native.model.lm_head.weight.data_ptr()
            or processor is None or processor.org_vocab_size != head.V or processor.scale != 1.0
            or processor.soft_cap is not None or model.lm_head.tp_size != 1
            or model.model.candidate_selector.top_k != 32):
        return
    model._spark_shared_proposal_head = SharedHead(head)
    log.info("DFlash2 shared rank-%d FP8 scorer with BF16 reranking, shortlist by input rows %s",
             head.r, _SHORTLIST)
