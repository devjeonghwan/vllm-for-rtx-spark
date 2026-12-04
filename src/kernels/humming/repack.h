// SPDX-License-Identifier: Apache-2.0
// Included in the private copy of Humming's pinned launcher translation unit.
// The weight transformation is the upstream weight_repack_nk specialization.
namespace spark_repack {
struct Entry {
  CUmodule module;
  CUfunction function;
};

static CUfunction find_function(const std::string &path, int64_t bits) {
  using Key = std::pair<CUcontext, std::string>;
  static std::mutex mutex;
  static std::map<Key, Entry> cached;
  std::lock_guard<std::mutex> guard(mutex);
  const Key key{get_current_context(), path};
  if (auto it = cached.find(key); it != cached.end()) return it->second.function;
  const MappedFile cubin(path);
  Entry entry{};
  check_curesult(cuModuleLoadData(&entry.module, cubin.data()), "repack cuModuleLoadData");
  auto symbol = std::string("_Z16weight_repack_nkILj") + std::to_string(bits)
              + "ELj16ELb1ELb0ELb0ELb0ELj0ELb0ELb1EEvPKjPjS1_jjjjj";
  const CUresult result = cuModuleGetFunction(&entry.function, entry.module, symbol.c_str());
  if (result != CUDA_SUCCESS) {
    cuModuleUnload(entry.module);
    check_curesult(result, "repack cuModuleGetFunction");
  }
  cached.emplace(key, entry);
  return entry.function;
}

Tensor weights(const Tensor input, int64_t bits, const std::string &path) {
  const int64_t device = input.get_device();
  ASSERT_CHECK(device >= 0 && input.dim() == 2 && input.scalar_type() == ScalarType::Int &&
               input.is_contiguous() && (bits == 4 || bits == 8), "unexpected Humming repack input");
  const auto n = static_cast<unsigned>(input.size(0));
  const auto k = static_cast<unsigned>(input.size(1) * (32 / bits));
  ASSERT_CHECK((bits == 8 && n == 2560 && k == 6144) ||
               (bits == 4 && (n == 13952 || n == 16384) && k == 2560), "unsupported Humming shape");
  DeviceContextGuard guard(device);
  Tensor output = torch_empty({k / 16, n * 16 * bits / 32}, ScalarType::Int, input.device());
  void *source = input.data_ptr(), *dest = output.data_ptr(), *zero_point = nullptr;
  unsigned rows=n, cols=k, interleave=3;
  void *args[] = {&source, &dest, &zero_point, &rows, &cols, &rows, &cols, &interleave};
  check_curesult(cuLaunchKernel(find_function(path,bits), n / 64, k / 64, 1,
                 32, 1, 1, 0, get_current_cuda_stream(device), args, nullptr), "repack cuLaunchKernel");
  return output;
}
}


COMMON_TORCH_LIBRARY_IMPL(vllm_spark_humming, CUDA, m) {
  m.impl("repack", COMMON_TORCH_BOX(&spark_repack::weights));
}

