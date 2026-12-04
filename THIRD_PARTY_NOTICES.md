# Third-party components

- vLLM 0.32.0: Apache-2.0. Selected Windows build and compatibility changes from SystemPanic/vllm-windows are incorporated in the patches. Builds start from upstream vLLM; the SystemPanic repository is not a separate install dependency. Revisions are recorded in `patches/vllm/manifest.json` and `sources.lock.json`.
- Qwen3.8 integration is based on myllmbox/qwen38-flash-next-recipe v5.3.1 and its pinned image. Original notices accompany the reused files.
- The CSF SM121a GPU object is the original object extracted from the recipe's `libmbx_marlin_csf.so`. It is bundled unchanged; its CUDA kernel source is not included. The Windows host code is included.
- b12x sources and policies retain their original Apache-2.0 notices. CuTe-generated kernels and NVIDIA DSL sources retain their separate notices; the compiler is a build dependency and is not bundled.
- DeepGEMM, FlashAttention CuTe, FlashMLA, MSA, TML-FA4 and Triton kernels use the pinned vLLM CMake dependency revisions and install rules, including the CUTLASS submodules. Their source notices and license files are retained in the wheel.
- PyTorch, CUDA and NVIDIA FlashAttention are installed from their official distributions. They are not built or redistributed by this project.
- The optional draft HEAD2 basis is the original recipe data file, not a trained or modified model supplied by this project.
- Bundled Python libraries are prepared from the fixed archives in `sources.lock.json`; project changes to FlashInfer are recorded under `patches/flashinfer/`. Original license files and notices are retained. Model weights are obtained separately under the model's license.
- oss-harmony 0.0.11 (Apache-2.0), tiktoken 0.14.0 (MIT) and llguidance 1.7.6 (MIT) use unchanged source archives pinned in `sources.lock.json`. Their validated native ARM64 packages are under `assets/python/`; rebuild scripts fetch the original sources into `.build/sources/`.
- HC up-projection and gate/mix fusion adapts Strata (Niko1221/Strata), MIT, commit `46c152a1310f77cd2f0ce2c7cd213962df14fe83`, `src/prefill/kernels.cu:2367-2496`. The maintained CUDA source and original license are under `src/kernels/hc_upmix/`.
- The sampling kernels under `src/kernels/sampling/` adapt the pinned vLLM Qrita top-k/top-p and rejection kernels, Apache-2.0. Their original copyright and Qrita paper attribution are retained in the sources.
- DFlash2 completed-layer target features follow z-lab/dflash at the revision recorded in `sources.lock.json`; external draft weights are obtained separately.
- DFlash2 context K-norm/RoPE reuses the original SGLang Apache-2.0 kernel; the adapter, original notice and license are in `src/kernels/dflash2/`. Candidate edge scoring reuses the pinned Apache-2.0 vLLM Beam source with its original notices.
- The optional DFlash2 full-vocabulary NVFP4 draft head reuses the recipe's quantizer and pinned vLLM Marlin path. Conversion applies to a separate draft copy; the target head is preserved.
- DFlash prefix handling incorporates vLLM PR #54163 and a local adaptation of the sliding-window attention changes from PR #54397. [Source revisions and upstream status](sources.lock.json)
- Small-batch Marlin verification uses FP4 conversion and BF16 matrix-multiply primitives adapted from [TensorFold 1.3.7](https://github.com/ashhart/TensorFold/tree/v1.3.7), copyright 2026 TensorFold contributors, under Apache-2.0.
- The SM121 attention projection kernels and launcher use code from [Humming](https://github.com/vllm-project/humming/tree/2a83a065c399b5b5b4f8e3963044173c935ff4db). [Apache-2.0 license](assets/licenses/humming/LICENSE)
