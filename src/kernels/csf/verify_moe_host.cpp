#include <array>
#include <cuda.h>
#include <mutex>
#include <unordered_map>

namespace {
alignas(16) const unsigned char code[] = {
#include "csf_verify_code.inc"
};
struct Kernels {
  CUmodule module;
  CUfunction gate_up, down;
};
std::mutex cache_mutex;
std::unordered_map<CUcontext, Kernels> modules;
} // namespace

extern "C" __declspec(dllexport) int rtx_csf_verify_abi() { return 1; }

extern "C" __declspec(dllexport) int
rtx_csf_verify_function(int gate, int allow_load, CUfunction *out) noexcept {
  if (!out)
    return CUDA_ERROR_INVALID_VALUE;
  *out = nullptr;
  CUcontext ctx{};
  CUresult rc = cuCtxGetCurrent(&ctx);
  if (rc != CUDA_SUCCESS || !ctx)
    return rc == CUDA_SUCCESS ? CUDA_ERROR_INVALID_CONTEXT : rc;
  try {
    std::lock_guard lock(cache_mutex);
    auto it = modules.find(ctx);
    if (it == modules.end()) {
      if (!allow_load)
        return 0;
      Kernels fresh{};
      rc = cuModuleLoadData(&fresh.module, code);
      if (rc != CUDA_SUCCESS)
        return rc;
      rc = cuModuleGetFunction(&fresh.gate_up, fresh.module, "x2_8");
      if (rc == CUDA_SUCCESS)
        rc = cuModuleGetFunction(&fresh.down, fresh.module, "x1_4");
      if (rc != CUDA_SUCCESS) {
        cuModuleUnload(fresh.module);
        return rc;
      }
      try {
        it = modules.emplace(ctx, fresh).first;
      } catch (...) {
        cuModuleUnload(fresh.module);
        throw;
      }
    }
    *out = gate ? it->second.gate_up : it->second.down;
    return 0;
  } catch (...) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
}

extern "C" __declspec(dllexport) int
rtx_csf_verify_launch(CUfunction kernel, CUstream stream, CUdeviceptr *tensors,
                      int n, int k, int slots, int routes, int split) noexcept {
  if (!kernel || !tensors || n % 64 || k % 16 || slots <= 0 || routes <= 0 ||
      (split != 8 && split != 4))
    return CUDA_ERROR_INVALID_VALUE;
  std::array<void *, 15> args{};
  for (int i = 0; i < 11; ++i)
    args[i] = &tensors[i];
  args[11] = &n;
  args[12] = &k;
  args[13] = &slots;
  args[14] = &routes;
  return cuLaunchKernel(kernel, n / 64, routes, 1, split * 32, 1, 1, 0, stream,
                        args.data(), nullptr);
}
