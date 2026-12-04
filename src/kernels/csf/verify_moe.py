"""Small routed NVFP4 matrix products over the existing Marlin and CSF buffers."""

import ctypes
from functools import lru_cache

import torch


def supports_routes(shape):
    """Row range qualified for the eight-route SM121 expert kernels."""
    return len(shape) == 2 and 1 <= shape[0] <= 128 and shape[1] == 10


def _valid_scale_planes(carrier, vectors, device):
    planes = getattr(carrier, "_mbx_csf", None)
    if not isinstance(planes, tuple) or len(planes) != 3:
        return False
    base, nibbles, literals = planes
    return (
        all(plane.device == device and plane.is_contiguous() for plane in planes)
        and base.dtype == torch.uint8
        and base.shape == (vectors,)
        and nibbles.dtype == torch.int32
        and nibbles.shape == (vectors, 2)
        and literals.dtype == torch.int32
        and literals.ndim == 2
        and literals.shape[0] > 0
        and literals.shape[1] == 4
    )


def supported_experts(layer, device):
    """The target must actually have selected Marlin and prepared its compact scales."""
    kernel = getattr(getattr(layer, "quant_method", None), "moe_kernel", None)
    if not getattr(getattr(kernel, "fused_experts", None), "_csf_moe_verify", False):
        return False
    return (_valid_scale_planes(getattr(layer, "w13_weight_scale", None), 512 * 160 * 1280 // 16, device)
            and _valid_scale_planes(getattr(layer, "w2_weight_scale", None), 512 * 40 * 2560 // 16, device))


def select(hidden, gate_weight, down_weight, gate_scale, down_scale, gate_global,
           down_global, route_ids, mixture, gate_supported):
    rows = tuple(route_ids.shape)
    if not supports_routes(rows):
        return None
    if hidden.shape != (rows[0], 2560) or hidden.dtype != torch.bfloat16 or not hidden.is_cuda:
        return None
    if route_ids.dtype != torch.int32 or mixture.dtype != torch.float32 or mixture.shape != rows:
        return None
    if gate_weight.shape != (512, 160, 2560) or down_weight.shape != (512, 40, 5120):
        return None
    if gate_weight.dtype != torch.int32 or down_weight.dtype != torch.int32:
        return None
    if any(t.device != hidden.device or not t.is_contiguous()
           for t in (hidden, gate_weight, down_weight, route_ids, mixture)):
        return None
    if any(scale is None or scale.device != hidden.device or scale.dtype != torch.float32
           or scale.numel() != 512 or not scale.is_contiguous() for scale in (gate_global, down_global)):
        return None
    if not (_valid_scale_planes(gate_scale, 512 * 160 * 1280 // 16, hidden.device)
            and _valid_scale_planes(down_scale, 512 * 40 * 2560 // 16, hidden.device)):
        return None
    return (8 if gate_supported else 0, 4)


@lru_cache(maxsize=1)
def _library():
    from ...runtime import artifact

    try:
        path, record = artifact("csf_verify")
        library = ctypes.CDLL(str(path))
    except (KeyError, OSError):
        return None
    if record.get("abi") != 1 or library.rtx_csf_verify_abi() != 1:
        return None
    integer, pointer = ctypes.c_int, ctypes.c_void_p
    library.rtx_csf_verify_function.argtypes = [integer, integer, ctypes.POINTER(pointer)]
    library.rtx_csf_verify_launch.argtypes = [
        pointer, pointer, ctypes.POINTER(ctypes.c_uint64), integer, integer, integer, integer, integer,
    ]
    return library


def bind(plan, device):
    if plan is None:
        return None
    with torch.cuda.device(device):
        if torch.cuda.get_device_capability(device) != (12, 1):
            return None
        library = _library()
        if library is None:
            return None
        # A graph can only use a module initialized in the current CUDA context.
        allow_load = not torch.cuda.is_current_stream_capturing()
        projections = []
        for gate, splits in zip((True, False), plan):
            if not splits:
                projections.append(None)
                continue
            function = ctypes.c_void_p()
            rc = library.rtx_csf_verify_function(gate, allow_load, ctypes.byref(function))
            if rc or not function:
                return None
            projections.append((function, splits))
        return projections


def launch(projection, hidden, weight, scale, global_scale, members, experts, padded,
           mixture, output, routes_per_input):
    function, splits = projection
    tensors = (hidden, weight, *scale._mbx_csf, global_scale, members, experts, padded, mixture, output)
    addresses = (ctypes.c_uint64 * len(tensors))(*(tensor.data_ptr() for tensor in tensors))
    with torch.cuda.device(hidden.device):
        # Alignment can omit invalid experts. Clear their contribution to the sum.
        output.zero_()
        rc = _library().rtx_csf_verify_launch(
            function, torch.cuda.current_stream(hidden.device).cuda_stream, addresses,
            output.shape[1], hidden.shape[1], routes_per_input, mixture.numel(), splits,
        )
    if rc:
        raise RuntimeError(f"CSF verification kernel returned CUDA error {rc}")
