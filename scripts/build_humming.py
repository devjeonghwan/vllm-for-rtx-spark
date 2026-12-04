"""Build the P14 Humming projection specializations and the private ARM64 launcher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "src/kernels/humming"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def device_digest(path):
    """Hash CUDA SASS, constants, launch metadata and shared-memory requirements."""
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected a little-endian ELF64 cubin")
    table = struct.unpack_from("<Q", data, 40)[0]
    width, count, string_index = struct.unpack_from("<HHH", data, 58)
    rows = [struct.unpack_from("<IIQQQQIIQQ", data, table + i * width) for i in range(count)]
    strings = rows[string_index]
    names = data[strings[4]:strings[4] + strings[5]]
    result = hashlib.sha256()
    for row in rows:
        name = names[row[0]:names.index(0, row[0])]
        if name.startswith((b".text.", b".nv.info", b".nv.constant", b".nv.shared.")):
            result.update(name + b"\0" + struct.pack("<QQ", row[2], row[5]))
            if row[1] != 8:  # SHT_NOBITS records static shared-memory size only.
                result.update(data[row[4]:row[4] + row[5]])
    return result.hexdigest()


def compile_kernel(name, work, toolkit, include):
    source = work / "kernel.cu"
    template = "out8" if name == "out8_m16" else name
    shutil.copyfile(KERNELS / (template + ".cu"), source)
    flags = ["-std=c++17", "-DHUMMING_DEBUG_KERNEL=0", "--ptxas-options=--register-usage-level=10"]
    if name == "out8_m16":
        flags.append("-DHUMMING_BLOCK_SHAPE_M=16")
    if name.startswith("repack"):
        flags.append("--use_fast_math")
    flags.extend(["--diag-suppress=39,161,174,177,940,1444", "-I" + str(include),
                  "-gencode=arch=compute_121a,code=sm_121a", "-cubin", "-O3",
                  "--expt-relaxed-constexpr", "--expt-extended-lambda", "--compiler-options=/O2"])
    subprocess.run([toolkit / "bin/nvcc.exe", "kernel.cu", "-o", "image.cubin", "--frandom-seed=42", *flags],
                   cwd=work, env=os.environ | {"NVCC_APPEND_FLAGS": "-Xcompiler=/Zc:preprocessor"}, check=True)
    return work / "image.cubin"


def compile_launcher(upstream, work, toolkit, destination):
    import torch
    from torch.utils.cpp_extension import include_paths

    # The private namespace lets the regular Humming package retain its own operators.
    launcher = work / "launcher"
    shutil.copytree(upstream / "humming/csrc/launcher", launcher)
    source = launcher / "launcher.cpp"
    cpp = source.read_text(encoding="utf8")
    decl = 'm.def("register_kernel(str cubin_path) -> (int, str)");'
    if (cpp.count("COMMON_TORCH_LIBRARY(humming,") != 1 or
            cpp.count("COMMON_TORCH_LIBRARY_IMPL(humming,") != 3 or cpp.count(decl) != 1):
        raise RuntimeError("Unexpected Humming dispatcher declarations")
    cpp = cpp.replace("COMMON_TORCH_LIBRARY(humming,", "COMMON_TORCH_LIBRARY(vllm_spark_humming,")
    cpp = cpp.replace("COMMON_TORCH_LIBRARY_IMPL(humming,", "COMMON_TORCH_LIBRARY_IMPL(vllm_spark_humming,")
    cpp = cpp.replace(decl, decl + '\n  m.def("repack(Tensor packed, int bits, str cubin) -> Tensor");')
    source.write_text(cpp + '\n#include "spark_repack.h"\n', encoding="utf8")
    shutil.copyfile(KERNELS / "repack.h", launcher / "spark_repack.h")

    torch_root = Path(torch.__file__).resolve().parent
    torch_lib = torch_root / "lib"
    includes = ["/I" + str(path) for path in [*include_paths(), toolkit / "include"]]
    # Keep __FILE__ diagnostics independent of the builder's temporary and installation paths.
    path_maps = [f"/pathmap:{work}=build", f"/pathmap:{torch_root}=torch", f"/pathmap:{toolkit}=cuda"]
    subprocess.run(["cl", "/nologo", "/O2", "/std:c++17", "/EHsc", "/MD", "/DNOMINMAX", "/LD",
                    "/experimental:deterministic", *path_maps, *includes,
                    "/DUSE_TORCH_STABLE_API=1", "/DTORCH_TARGET_VERSION=0x020B000000000000",
                    "launcher/launcher.cpp", "/link", "/Brepro", "/OUT:vllm_spark_humming.dll",
                    toolkit / "lib/arm64/cuda.lib", torch_lib / "torch_cpu.lib", torch_lib / "torch_cuda.lib",
                    "delayimp.lib", "/DELAYLOAD:nvcuda.dll"], cwd=work, check=True)
    shutil.copyfile(work / "vllm_spark_humming.dll", destination)


def build(upstream, cuda_root, output):
    nvcc = cuda_root / "bin/nvcc.exe"
    version = subprocess.check_output([nvcc, "--version"], text=True)
    if "release 13.5," not in version:
        raise RuntimeError("The qualified Humming kernels require CUDA Toolkit 13.5")
    expected = json.loads((KERNELS / "kernels.json").read_bytes())
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        work = Path(temporary)
        payload = work / "assets"
        payload.mkdir()
        for name, target in expected.items():
            binary = compile_kernel(name, work, cuda_root, upstream / "humming/include")
            if device_digest(binary) != target:
                raise RuntimeError(f"Unexpected {name} device code or launch configuration")
            binary.replace(payload / (name + ".cubin"))
        compile_launcher(upstream, work, cuda_root, payload / "vllm_spark_humming.dll")
        files = {p.name: digest(p) for p in sorted(payload.iterdir())}
        (payload / "manifest.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf8")
        payload.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--cuda-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    build(args.upstream.resolve(), args.cuda_root.resolve(), args.output.resolve())
