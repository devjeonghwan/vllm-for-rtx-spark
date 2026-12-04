<p align="center">
<img src="assets/vllm.png" alt="vLLM" width="80">
</p>

<h1 align="center">vLLM for RTX Spark</h1>

<p align="center">Optimized vLLM inference for NVIDIA RTX Spark N1X on Windows ARM64.</p>

## Supported models

| Model | Precision | Default recipe |
|---|---|---|
| [Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | NVFP4 / MXFP8 | [DFlash2 + MTP, 96 GB](configs/qwen3.8-flash-next/gpu-96gb-dflash2-mtp.yaml) |
| [Gemma 4 12B IT FP8 Dynamic](https://huggingface.co/RedHatAI/gemma-4-12B-it-FP8-Dynamic) | FP8, text only | [8 GB BF16 KV](configs/gemma4-12b-fp8/text.yaml) |

## Install

Requirements: ARM64 Python 3.13 and an NVIDIA driver compatible with CUDA 13.4.

- Set GPU memory to 96 GB, leaving 32 GB for Windows.
- Set the Windows paging file to 98,304 MB initial / 131,072 MB maximum ([details](https://forums.developer.nvidia.com/t/rtx-spark-on-windows-cuda-allocations-consume-system-commit-even-with-96-gib-dedicated-gpu-memory/386453)).
- Qwen3.8-Flash-Next-FP4-Local needs at least 32 GB of free NVMe space for its PLE cache.

Download and extract the ARM64 ZIP from [Releases](https://github.com/devjeonghwan/vllm-for-rtx-spark/releases), then install with Python/pip:

```powershell
.\scripts\install.ps1 -Python python
```

Or, with uv installed:

```powershell
uv python install cpython-3.13-windows-aarch64-none
.\scripts\install.ps1 -UseUv
```

`-UseUv` uses the active virtual environment or creates `.venv`; `-Environment <path>` overrides it. Download model weights separately.

## Run

OpenAI-compatible API: `http://127.0.0.1:8000/v1`.

### Qwen3.8-Flash-Next-FP4-Local profiles

```powershell
.\.venv\Scripts\vllm.exe serve C:\models\Qwen3.8-Flash-Next-FP4-Local --config configs\qwen3.8-flash-next\gpu-96gb-dflash2-mtp.yaml --monitor
```

The first start prepares the PLE cache and can take several minutes.

| 96 GB preset | Context | Slots | KV budget |
|---|---:|---:|---:|
| [DFlash2 + MTP (default)](configs/qwen3.8-flash-next/gpu-96gb-dflash2-mtp.yaml) | 262,144 | 16 | 13.52 GB |
| [DFlash2 + MTP (performance)](configs/qwen3.8-flash-next/gpu-96gb-dflash2-mtp-performance.yaml) | 262,144 | 16 | 13.52 GB |
| [FAST MTP](configs/qwen3.8-flash-next/gpu-96gb-fast-mtp.yaml) | 409,600 | 16 | 18 GB |

### Gemma 4 12B IT FP8 Dynamic profiles

```powershell
.\.venv\Scripts\vllm.exe serve C:\models\gemma-4-12B-it-FP8-Dynamic --config configs\gemma4-12b-fp8\text.yaml --monitor
```

| Estimated GPU use | KV budget | Profile |
|---|---:|---|
| 25 GB | 8 GB | [Default](configs/gemma4-12b-fp8/text.yaml) |

## Monitor
<p align="center">
<img src="assets/monitor-screenshot.png" alt="monitor" width="960">
</p>

With `--monitor`, open `http://127.0.0.1:8000/monitor/`. The Windows tray icon reopens the dashboard after closing the browser.

## Benchmarks

### Qwen3.8-Flash-Next-FP4-Local

#### vs. NVIDIA's llama.cpp recipe

| Source | Profile | Benchmark | Result |
|---|---|---|---:|
| This project | DFlash2 + MTP (performance) | AA-AgentPerf-local, full replay (best of 3) | **674.72 s** |
| This project | DFlash2 + MTP (performance) | SPEED-Bench coding, 80 conversations | **65.83 tok/s** |
| This project | DFlash2 + MTP (default) | AA-AgentPerf-local, full replay | 704.50 s |
| This project | DFlash2 + MTP (default) | SPEED-Bench coding, 80 conversations | 63.60 tok/s |
| This project | FAST MTP | AA-AgentPerf-local, full replay | 720.81 s |
| This project | FAST MTP | SPEED-Bench coding, 80 conversations | 53.53 tok/s |
| TensorFold 1.3.7 | MTP, BF16 KV[^tensorfold-profile] | AA-AgentPerf-local, full replay | 1,225.13 s |
| TensorFold 1.3.7 | MTP, BF16 KV[^tensorfold-profile] | SPEED-Bench coding, 80 conversations | 54.70 tok/s |
| NVIDIA[^nvidia-recipe] | llama.cpp (IQ4_XS) | AA-AgentPerf-local, full replay | 1,029.10 s |
| NVIDIA[^nvidia-recipe] | llama.cpp (IQ4_XS) | SPEED-Bench coding, 80 conversations | 36.58 tok/s |

[^tensorfold-profile]: NVFP4 / MXFP8 weights, 98,304-token context, five slots.

[^nvidia-recipe]: NVIDIA uses IQ4_XS. The local vLLM results use NVFP4 and different benchmark clients. [NVIDIA Windows recipe](https://github.com/NVIDIA/local-ai-inference-recipes/blob/bb515086841e7a81e7d51925561338e7dee35023/models/qwen/qwen3.8-flash-next/rtx-spark/windows/llama-cpp/78gb/iq4-xs/vision-mtp/performance.yaml)

#### vs. the community TensorFold port (sparkDash)

Decode tok/s at one and five concurrent streams. Five-stream results are aggregate. P14 figures are medians of three runs. [Benchmark protocol](benchmarks/README.md#sparkdash)

| Source | Profile | Device | Code ×1 (tok/s) | Prose ×1 (tok/s) | Code ×5 (tok/s) | Prose ×5 (tok/s) |
|---|---|---|---:|---:|---:|---:|
| This project | DFlash2 + MTP (performance) | ProArt P14 | **116.65** | 71.88 | 261.32 | 178.99 |
| This project | DFlash2 + MTP (default) | ProArt P14 | 115.78 | **74.41** | **261.45** | **180.59** |
| TensorFold 1.2.7-win1 | MTP, FP8 KV | ProArt P14 | 95.61 | 65.07 | 196.79 | 154.82 |
| TensorFold 1.2.7-win1 | MTP, FP8 KV | ProArt GR1X[^community-gr1x] | 98.6 | 68.2 | 211.1 | 162.9 |

[^community-gr1x]: GR1X results from the port author. [Forum post](https://forums.developer.nvidia.com/t/99-tok-s-native-windows-arm64-inference-on-rtx-spark-qwen3-8-flash-next-fp4-recipe-one-click-release/389832) · [Results by concurrency](https://github.com/edisonchan/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold-RTX-Spark/blob/2026.11.22-1805/README.en.md#b-performance-sparkdash-this-machine-windows-11-arm64)

### Workload throughput

| Model | Concurrency | Mixed tok/s | Code tok/s | JSON schema tok/s | Prose tok/s |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next-FP4-Local, DFlash2 + MTP (performance) | 1 | 75.59 | 67.89 | 47.23 | 45.04 |
| Qwen3.8-Flash-Next-FP4-Local, DFlash2 + MTP (performance) | 16 | 250.89 | 323.29 | 267.14 | 241.93 |
| Qwen3.8-Flash-Next-FP4-Local, DFlash2 + MTP (default) | 1 | 79.08 | 66.70 | 48.84 | 43.29 |
| Qwen3.8-Flash-Next-FP4-Local, DFlash2 + MTP (default) | 16 | 239.26 | 313.24 | 256.73 | 233.44 |
| Qwen3.8-Flash-Next-FP4-Local, FAST MTP | 1 | 60.58 | 55.63 | 47.45 | 41.93 |
| Qwen3.8-Flash-Next-FP4-Local, FAST MTP | 16 | 231.30 | 292.80 | 247.15 | 221.88 |
| Qwen3.8-Flash-Next, TensorFold 1.3.7 | 1 | 70.38 | 63.83 | 48.60 | 39.70 |
| Qwen3.8-Flash-Next, TensorFold 1.3.7 | 16 | 173.55 | 215.15 | 171.05 | 156.28 |
| Gemma 4 12B IT FP8 Dynamic | 1 | 17.00 | 16.85 | 16.95 | 16.90 |
| Gemma 4 12B IT FP8 Dynamic | 16 | 237.70 | 237.70 | 232.13 | 238.50 |

[See prompts, settings and runner](benchmarks/README.md).

## Build

Requires native ARM64 Python 3.13, Visual Studio ARM64 C++ tools and CUDA Toolkit 13.4.

```powershell
python -m pip install --only-binary=:all: -r requirements\runtime.txt -r requirements\vendor.txt -r requirements\build.txt
.\scripts\build-vllm.ps1 -Python python
```

The project targets vLLM 0.32.0. Source and build requirements are pinned in [manifest.json](patches/vllm/manifest.json) (bundled as `manifest.json` in the installation ZIP); prebuilt native assets are included. See [source preparation](scripts/README.md) for source archives and patches.

[Configuration](configs/README.md) · [Tests](tests/README.md) · [Source revisions](sources.lock.json) · [Third-party notices](THIRD_PARTY_NOTICES.md)
