"""W8A16 Marlin projections for DFlash2 query weights."""

import torch
from torch import nn

from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    prepare_fp8_layer_for_marlin,
)


@torch.no_grad()
def quantize_rows(weight, chunk_rows=2048):
    """Quantize each output channel independently, bounding FP32 scratch."""
    quantized = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty(weight.shape[0], dtype=torch.float32, device=weight.device)
    limit = torch.finfo(quantized.dtype).max
    for start in range(0, weight.shape[0], chunk_rows):
        rows = slice(start, start + chunk_rows)
        values = weight[rows].float()
        maximum = values.abs().amax(dim=1)
        scale = torch.where(maximum > 0, maximum / limit, torch.ones_like(maximum))
        scales[rows].copy_(scale)
        quantized[rows].copy_(values.div_(scale[:, None]).clamp_(-limit, limit))
    return quantized, scales


class Fp8MarlinProjection(nn.Module):
    def __init__(self, weight):
        super().__init__()
        if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda:
            raise ValueError("DFlash2 query projections require a 2D CUDA BF16 weight")
        self.output_size_per_partition, self.input_size_per_partition = weight.shape
        self.orig_dtype = weight.dtype
        values, scales = quantize_rows(weight)
        self.weight = nn.Parameter(values, requires_grad=False)
        self.weight_scale = nn.Parameter(scales, requires_grad=False)
        prepare_fp8_layer_for_marlin(self, size_k_first=False)

    def forward(self, hidden_states):
        return apply_fp8_marlin_linear(
            hidden_states, self.weight, self.weight_scale, None,
            self.output_size_per_partition, self.input_size_per_partition, None,
        )


def build_projection(weight):
    return Fp8MarlinProjection(weight)
