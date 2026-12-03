# Benchmarks

Run the [README benchmarks](../README.md#benchmarks) from the repository root against a running server. Use the model ID from `/v1/models` for `MODEL_ID`. Both the [DFlash2 + MTP default](../configs/qwen3.8-flash-next/gpu-96gb-dflash2-mtp.yaml) and [FAST MTP](../configs/qwen3.8-flash-next/gpu-96gb-fast-mtp.yaml) serve `Qwen/Qwen3.8-Flash-Next`.

| Directory | Contents |
|---|---|
| [throughput/](throughput/) | Workload runner and fixed prompts |
| [reference/](reference/README.md) | NVIDIA reference benchmarks and upstream tools |
| [sparkdash/](sparkdash/) | Community sparkDash benchmark runners |
| [tests/](tests/) | Offline runner tests |
| `results/` | Local outputs, excluded from Git |

## Workload throughput

Start vLLM with `--enable-prefix-caching`. Install the client dependency with pip and run the benchmark.

```powershell
python -m pip install -r benchmarks/requirements.txt
python benchmarks/throughput/run.py --base-url http://127.0.0.1:8000 --model MODEL_ID --output benchmarks/results/throughput --execute
```

Alternatively, run it with uv.

```powershell
uv run --no-project --with-requirements benchmarks/requirements.txt python benchmarks/throughput/run.py --base-url http://127.0.0.1:8000 --model MODEL_ID --output benchmarks/results/throughput --execute
```

Use a fresh output directory for each run. Omit `--execute` to preview the plan. For TensorFold 1.3.7, use `benchmarks/throughput/run_tensorfold.py` with the same arguments to count its native stream tokens.

Each run measures Mixed, Code, JSON schema and Prose at 1 and 16 clients. Mixed cycles through eight prompts. Each workload and concurrency uses one 32-token warmup followed by two 20-second windows. The DFlash2 + MTP result averages four windows from two runs on the same server. FAST MTP averages two windows from one run.

Sampling uses temperature 1, top-p 0.95, thinking off, natural EOS and a 512-token output cap. Other sampling parameters follow the model's generation config.

Throughput is the mean number of output tokens received per second inside the measured windows, summed across clients. The vLLM runner counts SSE token IDs and checks their total against completion usage.

The JSON workload checks EOS-complete responses against the schema and marks capped responses incomplete. The output directory contains settings, prompts, streams and per-request results.

## NVIDIA reference

| Benchmark | Workload | Metric |
|---|---|---|
| SPEED-Bench coding | 80 coding conversations | Mean decode tok/s, higher is better |
| AA-AgentPerf-local | Full recorded agent replay | Completion seconds, lower is better |

[Reference setup, quantization and timing definitions](reference/README.md)

## sparkDash

Use Node.js 24 with the pinned sparkDash client and the DFlash2 + MTP preset.

```powershell
$sparkDash = "benchmarks/results/sparkDash-upstream"
git clone https://github.com/MiaAI-Lab/sparkDash.git $sparkDash
git -C $sparkDash checkout --detach e8df8638ec00a2e003211947ef7148763a381396
npm.cmd --prefix $sparkDash ci --omit=dev --ignore-scripts
node benchmarks/sparkdash/run.mjs --checkout $sparkDash --model Qwen/Qwen3.8-Flash-Next --repeat 3 --execute
```

For the TensorFold port, add `--base-url http://127.0.0.1:8888` and use `--model Qwen3.8-Flash-Next`. Both P14 configurations use the NVIDIA NVFP4 checkpoint with a 262,144-token context limit and FP8 target KV cache.

Run three sweeps on the same server and report the median for each workload and concurrency. Each sweep runs the upstream prose and code prompts at one through five concurrent streams with a 32-token warmup, 400 output tokens per request, temperature 0, top-p 1, top-k 20 and thinking off. sparkDash excludes each stream's first token and measures aggregate decode from the earliest first token to the latest last token.
