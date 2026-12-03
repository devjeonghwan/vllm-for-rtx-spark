"""Content identity for a live CUDA tensor, using ordered 4 KiB SHA-256 leaves."""
import ctypes
import functools
import hashlib
import platform
import struct
import sys

LEAF_BYTES = 4096
ALGORITHM = "sha256-tree-4096-v1"
DOMAIN = b"RTX-QWEN-HEAD-SHA256-4096-V1\x00"


def reduce_leaves(byte_count, leaves):
    leaf_count = (byte_count + LEAF_BYTES - 1) // LEAF_BYTES
    if byte_count <= 0 or memoryview(leaves).nbytes != leaf_count * 32:
        raise ValueError("Invalid tensor or SHA-256 leaf extent")
    root = hashlib.sha256(DOMAIN + struct.pack("<Q", byte_count))
    root.update(leaves)
    return root.hexdigest()


@functools.lru_cache(maxsize=1)
def _native():
    from ...runtime import artifact

    path, record = artifact("head_fingerprint")
    library = ctypes.CDLL(str(path), winmode=0x100 | 0x1000)
    version = library.rtx_head_fingerprint_abi
    version.argtypes = []
    version.restype = ctypes.c_int
    if record.get("abi") != 1 or version() != 1:
        raise RuntimeError("Unsupported CUDA SHA-256 leaf ABI")
    fn = library.rtx_head_fingerprint_leaves
    pointer, size = ctypes.c_void_p, ctypes.c_uint64
    fn.argtypes = [pointer, size, pointer, size, pointer]
    fn.restype = ctypes.c_int
    return fn


def supported(weight):
    import torch

    return (sys.platform == "win32" and platform.machine().lower() in {"arm64", "aarch64"}
            and weight.is_cuda and torch.cuda.get_device_capability(weight.device) == (12, 1))


def digest_weight(weight):
    import torch

    if not weight.is_cuda or not weight.is_contiguous() or not weight.numel():
        raise ValueError("The head fingerprint requires nonempty contiguous CUDA storage")
    size = weight.numel() * weight.element_size()
    count = (size + LEAF_BYTES - 1) // LEAF_BYTES
    with torch.cuda.device(weight.device):
        leaves = torch.empty((count, 32), device=weight.device, dtype=torch.uint8)
        result = _native()(weight.data_ptr(), size, leaves.data_ptr(), leaves.numel(),
                           torch.cuda.current_stream(weight.device).cuda_stream)
        if result:
            raise RuntimeError(f"CUDA SHA-256 leaf kernel returned error {result}")
        host = leaves.cpu().numpy()
    view = memoryview(host).cast("B")
    return {"algorithm": ALGORITHM, "digest": reduce_leaves(size, view), "bytes": size,
            "D2H_bytes": len(view), "max_CPU_chunk_bytes": len(view),
            "CPU_tobytes_copy_bytes": 0, "GPU_full_weight_clone_bytes": 0,
            "weights_written_to_files": False}
