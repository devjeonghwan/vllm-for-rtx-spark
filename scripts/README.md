# Source preparation

| Code | Location |
|---|---|
| Maintained kernels and Windows bindings | `src/kernels/` |
| Model and recipe integration | `src/recipes/` |
| Changes to upstream vLLM | `patches/vllm/` |
| Changes to FlashInfer | `patches/flashinfer/` |
| External source revisions and archive checksums | [sources.lock.json](../sources.lock.json) |

The model integration includes code adapted from myllmbox. [Third-party notices](../THIRD_PARTY_NOTICES.md)

From the repository root, prepare the pinned vLLM source in a new directory. Pass `--upstream-dir <path>` to use an existing checkout at the pinned commit.

```powershell
python scripts/build_vllm.py prepare --source-dir .build/vllm-src
```

To prepare the pinned Python dependencies and native binding sources, run the command for the component you need.

```powershell
python scripts/prepare_dependencies.py runtime
python scripts/prepare_dependencies.py flashinfer-native
python scripts/prepare_dependencies.py oss-harmony
python scripts/prepare_dependencies.py tiktoken
python scripts/prepare_dependencies.py llguidance
```

Archives are cached in `.build/downloads/`, Python dependencies in `.build/vendor/`, and native binding sources in `.build/sources/`. Use `--offline` with a populated archive cache or `--output <directory>` to prepare changed inputs in a fresh directory. Prebuilt ARM64 Python bindings are in `assets/python/`.

Rebuild the SM121 attention projection kernels and ARM64 launcher with CUDA 13.5 using `scripts/build-native-assets.ps1 -Components humming -Install`.
