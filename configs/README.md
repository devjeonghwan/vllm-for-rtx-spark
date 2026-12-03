# Configuration

Pass the preset to `vllm serve` with `--config`.

- [Qwen DFlash2 + MTP (default)](qwen3.8-flash-next/gpu-96gb-dflash2-mtp.yaml) uses `dual_draft_cache` to switch proposers when the engine is idle.
- [Qwen FAST MTP](qwen3.8-flash-next/gpu-96gb-fast-mtp.yaml) uses native MTP with HEAD2.
- [Gemma 4 12B FP8](gemma4-12b-fp8/text.yaml) serves text with BF16 KV cache.

Use standard vLLM settings for revision, context length, KV precision, batch size,
sampling and backends. Qwen target RoPE settings in `hf-overrides` also apply to
native MTP. DFlash2 keeps its own RoPE settings.

Under `additional-config.rtx_spark`, `model` selects the recipe. Omit it for
automatic selection or set `model: "none"` to disable recipe hooks and defaults.
Native providers still initialize. With `"none"`, omit recipe-specific options and
supply any required loader settings and target or draft context overrides yourself.

For Qwen, `draft_fp8` enables FP8 for the MTP drafter. Use `cute_mode` and
`csf_backend` to select Qwen kernel providers. Both recipes support
`breakable_cudagraph`. Gemma also supports `fused_fp8` for channelwise FP8 linear layers.

## Qwen HEAD2

| Key | Default | Meaning | Environment variable |
|---|---|---|---|
| `draft_head2` | `true` | Enable the two-stage MTP draft head | |
| `draft_head2_basis` | Bundled Qwen basis | Basis file path, relative to the working directory or absolute | `MBX_DRAFT_HEAD2` |
| `draft_head2_k` | `2048` | Candidate count, capped at the vocabulary size | `MBX_DRAFT_HEAD2_K` |
| `draft_head2_scorer` | `fp8` | Scorer precision (`fp8` or `fp4`) | `MBX_DRAFT_HEAD2_SCORER` |

Explicit YAML settings take precedence over environment variables, then recipe
defaults. With `draft_head2: false`, omit the basis, candidate count and scorer.

## Resource and depth policy overrides

| Setting | Interface |
|---|---|
| Runtime cache root | `VLLM_RTX_SPARK_CACHE` |
| PLE NVMe cache directory | `MBX_PLE_NVME_DIR` |
| PLE I/O threads / queue depth | `MBX_PLE_NVME_THREADS` / `MBX_PLE_QD` |
| PLE prefetch / async capacity | `MBX_PLE_ASYNC_PREFETCH` / `MBX_PLE_ASYNC_MAX` |
| Dynamic MTP policy JSON | `MBX_DEPTH_CFG` |
| MTP draft depth bounds | `rtx_spark.draft_min_depth` / `rtx_spark.draft_max_depth` |

Depth bounds override the corresponding values in the `MBX_DEPTH_CFG` policy
or, when unset, the bundled policy.
