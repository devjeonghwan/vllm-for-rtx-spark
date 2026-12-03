"""Project the admissible BF16 vocabulary for a single grammar-constrained request."""
import ctypes as C
from functools import cache
import logging

import numpy as np
import torch


_VOCAB = 248320
_HIDDEN = 2560
_ROWS = (2, 4, 8)
_log = logging.getLogger("vllm.rtx_spark")


def sparse_mask(mask, rows):
    if (not isinstance(mask, np.ndarray) or mask.dtype != np.int32
            or rows not in _ROWS or mask.shape != (rows, _VOCAB // 32)
            or not mask.flags.c_contiguous):
        return False
    # Counting nonempty 32-token words keeps the CPU check bounded and
    # reflects how many independent CUDA blocks will read the head.
    return np.count_nonzero(np.bitwise_or.reduce(mask, axis=0)) <= 512


@cache
def _kernel():
    from .lossless_head import load_native

    library, _ = load_native()
    launch = library.rtx_lossless_head_masked
    launch.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_int, C.c_void_p]
    launch.restype = C.c_int
    _log.info("Using the sparse BF16 vocabulary projection for eligible grammar masks")
    return library, launch


def project(hidden, weight, mask):
    with torch.cuda.device(hidden.device):
        device_mask = torch.from_numpy(mask).to(hidden.device)
        out = hidden.new_empty((len(hidden), _VOCAB))
        status = _kernel()[1](hidden.data_ptr(), weight.data_ptr(), device_mask.data_ptr(),
                              out.data_ptr(), len(hidden), _VOCAB, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"RTX Spark sparse BF16 vocabulary launch failed with status {status}")
    return out


def try_project(runner, batch, grammar, hidden):
    from vllm import envs
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import Qwen4ExpLowLatencyEmbeddingMethod
    from .lossless_head import TargetLosslessLogitsProcessor

    if (batch.num_reqs != 1 or tuple(batch.req_ids) != tuple(grammar.structured_output_request_ids)
            or hidden.ndim != 2 or hidden.shape[1] != _HIDDEN or hidden.shape[0] not in _ROWS
            or not hidden.is_cuda or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous()
            or hidden.is_neg() or hidden.is_conj() or hidden.data_ptr() % 16
            or int(batch.cu_num_logits_np[-1]) != len(hidden)
            or envs.VLLM_BATCH_INVARIANT or torch.compiler.is_compiling()):
        return None
    mask = grammar.grammar_bitmask
    if not sparse_mask(mask, len(hidden)):
        return None
    model = runner.model
    language = model.get_language_model() if hasattr(model, "get_language_model") else model
    processor = getattr(language, "logits_processor", None)
    if (type(processor) is not TargetLosslessLogitsProcessor or processor.logits_as_input
            or processor.scale != 1 or processor.soft_cap is not None):
        return None
    head = language.lm_head
    weight = head.weight
    if (head.tp_size != 1 or type(head.quant_method) is not Qwen4ExpLowLatencyEmbeddingMethod
            or "apply" in vars(head.quant_method) or weight is not processor._source_weight()
            or weight.shape != (_VOCAB, _HIDDEN) or weight.dtype != torch.bfloat16
            or weight.device != hidden.device or not weight.is_contiguous() or weight.data_ptr() % 16
            or (torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad))):
        return None
    return project(hidden, weight, mask)[:, :processor.org_vocab_size]
