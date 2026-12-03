"""Project small Qwen verifier batches using a lossless copy of the BF16 vocabulary."""
import ctypes as C
import logging
import weakref

import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from .head_codec import pack


_SHAPE = (248320, 2560)
_ROWS = (2, 4, 8)
log = logging.getLogger("vllm.rtx_spark")


def load_native():
    from ...runtime import artifact

    path, record = artifact("lossless_head")
    library = C.CDLL(str(path))
    library.rtx_lossless_head_abi.argtypes = []
    library.rtx_lossless_head_abi.restype = C.c_int
    if record.get("abi") != 1 or library.rtx_lossless_head_abi() != 1:
        raise RuntimeError("Unexpected RTX Spark lossless verifier head ABI")
    launch = library.rtx_lossless_head_bf16
    launch.argtypes = [C.c_void_p] * 6 + [C.c_int, C.c_int, C.c_void_p]
    launch.restype = C.c_int
    return library, launch


class TargetLosslessLogitsProcessor(LogitsProcessor):
    def __init__(self, original, weight, planes):
        super().__init__(original.vocab_size, original.org_vocab_size, original.scale,
                         original.logits_as_input, original.soft_cap)
        self.use_all_gather = original.use_all_gather
        self.head_dtype = original.head_dtype
        self._source_weight = weakref.ref(weight)
        for name, plane in zip(("mantissa", "nibbles", "exponent_tags", "exceptions"), planes, strict=True):
            self.register_buffer(name, plane, persistent=False)
        self._library, self._launch = load_native()

    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        from vllm import envs
        from vllm.models.qwen4_exp.nvidia.low_latency_gemm import Qwen4ExpLowLatencyEmbeddingMethod

        x = hidden_states
        if (torch.compiler.is_compiling() or envs.VLLM_BATCH_INVARIANT or embedding_bias is not None
                or type(lm_head.quant_method) is not Qwen4ExpLowLatencyEmbeddingMethod
                or lm_head.weight is not self._source_weight() or "apply" in vars(lm_head.quant_method)
                or not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda
                or lm_head.weight.device != self.mantissa.device
                or x.device != self.mantissa.device or x.shape[0] not in _ROWS or x.shape[1] != _SHAPE[1]
                or not x.is_contiguous() or x.is_neg() or x.is_conj() or x.data_ptr() % 16
                or (torch.is_grad_enabled() and (x.requires_grad or lm_head.weight.requires_grad))):
            return super()._apply_head(lm_head, hidden_states, embedding_bias)
        y = x.new_empty((x.shape[0], _SHAPE[0]))
        with torch.cuda.device(x.device):
            status = self._launch(x.data_ptr(), self.mantissa.data_ptr(), self.nibbles.data_ptr(),
                                  self.exponent_tags.data_ptr(), self.exceptions.data_ptr(), y.data_ptr(),
                                  x.shape[0], _SHAPE[0], torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"RTX Spark lossless BF16 head launch failed with status {status}")
        return y


def install(model, config):
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import Qwen4ExpLowLatencyEmbeddingMethod

    language = model.get_language_model() if hasattr(model, "get_language_model") else model
    original, head = language.logits_processor, language.lm_head
    if isinstance(original, TargetLosslessLogitsProcessor):
        return
    if (type(language).__name__ != "Qwen4ExpForCausalLM" or type(original) is not LogitsProcessor
            or type(head.quant_method) is not Qwen4ExpLowLatencyEmbeddingMethod
            or config.lora_config is not None or config.parallel_config.pipeline_parallel_size != 1
            or head.tp_size != 1 or original.head_dtype not in (None, torch.bfloat16)):
        raise ValueError("target_lossless_bf16_head requires the original Qwen BF16 TP1/PP1 head without LoRA")
    weight = head.weight
    if (tuple(weight.shape) != _SHAPE or weight.dtype != torch.bfloat16 or not weight.is_cuda
            or not weight.is_contiguous() or torch.cuda.get_device_capability(weight.device) != (12, 1)):
        raise ValueError("Expected the Qwen BF16 vocabulary on a native SM121 device")
    planes, unusual = pack(weight, torch)
    if unusual:
        log.info("Qwen head contains nonfinite or subnormal BF16 weights, using the original projection")
        return
    replacement = TargetLosslessLogitsProcessor(original, weight, planes)
    language.logits_processor = replacement.train(original.training)
    head._rtx_static_weight_projection = "target_lossless_bf16_head"
    log.info("Enabled lossless BF16 Qwen target head, rows=%s, additional packed bytes=%d",
             _ROWS, sum(p.numel() * p.element_size() for p in planes))
