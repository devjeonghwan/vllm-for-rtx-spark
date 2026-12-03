"""Lossless BF16 planes for a fixed-width GPU vocabulary projection."""
def pack(weight, torch, chunk_rows=1024):
    if weight.dtype != torch.bfloat16 or weight.ndim != 2 or weight.shape[1] % 64 or not weight.is_contiguous():
        raise ValueError("Expected a contiguous BF16 matrix in 64-value groups")
    n, k = weight.shape
    device = weight.device
    sign_mantissa = torch.empty((n, k), dtype=torch.uint8, device=device)
    nibbles = torch.empty((n, k // 2), dtype=torch.uint8, device=device)
    tags = torch.empty((n, k // 64), dtype=torch.int32, device=device)
    exceptions = []
    exception_count = 0
    unusual = torch.zeros((), dtype=torch.bool, device=device)
    with torch.no_grad():
        for first in range(0, n, chunk_rows):
            last = min(first + chunk_rows, n)
            bits = weight[first:last].view(torch.int16).reshape(-1, 64)
            exponent = ((bits >> 7) & 255).to(torch.uint8)
            # Both signed zeros are exactly representable. Keep the default
            # arithmetic for a checkpoint containing NaNs, infinities or subnormals.
            unusual.logical_or_(((exponent == 255) | ((exponent == 0) & ((bits & 127) != 0))).any())
            low = exponent.amin(dim=1)
            offsets = exponent - low[:, None]
            sign_mantissa[first:last].copy_(((bits & 127) | ((bits >> 8) & 128)).reshape(last-first, k))
            nibbles[first:last].copy_(((offsets[:, ::2] & 15) | (offsets[:, 1::2] << 4)).reshape(last-first, k//2))
            tag = low.int()
            indices = torch.nonzero(offsets.amax(dim=1) > 15).flatten()
            count = indices.numel()
            if count:
                tag[indices] = torch.arange(256+exception_count, 256+exception_count+count, device=device, dtype=torch.int32)
                exceptions.append(exponent.index_select(0, indices))
                exception_count += count
            tags[first:last].copy_(tag.reshape(last-first, k//64))
    raw = torch.cat(exceptions) if exceptions else torch.zeros((1,64), dtype=torch.uint8, device=device)
    return (sign_mantissa, nibbles, tags, raw), bool(unusual.item())
