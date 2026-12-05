# Configuration

Pass the preset to `vllm serve` with `--config`.

- [Qwen DFlash2 + MTP (default)](qwen3.8-flash-next/gpu-96gb-dflash2-mtp.yaml) uses `dual_draft_cache` to switch proposers when the engine is idle.
- [Qwen DFlash2 + MTP (performance)](qwen3.8-flash-next/gpu-96gb-dflash2-mtp-performance.yaml) uses Humming attention projections, CSF MoE verification and a 16-column HC tile.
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

## Qwen performance kernels

Set these choices under `additional-config.rtx_spark.optimizations`.

| Key | Choices | Default |
|---|---|---|
| `target_attention_projections` | Select `input: nvfp4`, `output: mxfp8`, or both. The small-row `backend` can be `marlin` (default) or `humming`. | Omit the block to use the model's configured linear backend. |
| `moe_verify_backend` | `inherit` uses the configured MoE backend. `csf` specializes eligible Marlin expert batches of 1–128 rows. | `inherit` |
| `hc_down_silu_tile` | `8` or `16` columns for the eight-row HC down projection with SiLU. | `8` |
| `dflash2_adaptive_greedy_batches` | For 2–7 unconstrained greedy requests, select 3 or 7 DFlash2 draft tokens from verified output lengths and step times. | `false` |
| `dflash2_sampled_c1_head` | `inherit` keeps the configured proposal head. In the DFlash2 + MTP preset, `full` scores the entire draft vocabulary when decoding one request at temperature above zero. | `inherit` |

Target projection overrides require the MBX loader and an MXFP8 linear backend of `b12x` or `auto`.
The dual-proposer preset requires `input: nvfp4`. CSF verification requires Marlin as the active MoE backend.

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
