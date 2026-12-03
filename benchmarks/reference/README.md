# NVIDIA reference benchmarks

The [README comparison](../../README.md#vs-nvidias-llamacpp-recipe) uses vLLM with NVFP4 and [NVIDIA's Windows llama.cpp recipe](https://nvidia.github.io/local-ai-inference-recipes/hardware/rtx-spark/index.html?model=qwen%2Fqwen3.8-flash-next&os=windows&backend=llama-cpp&memory=78&precision=iq4-xs&variant=vision-mtp&memoryConfig=128) with IQ4_XS.

## SPEED-Bench coding

The coding split contains 80 conversations and 89 requests, sent in dataset order at concurrency 1. Follow-up turns retain generated assistant history. Generation uses natural EOS and an 8,192-token output cap.

The preparation script verifies the [dataset snapshot](https://huggingface.co/datasets/nvidia/SPEED-Bench/tree/454f88454792dfa3ccfd7ef15fff248efde44cd1) and restores the ten masked prompts from their original sources. [NVIDIA data preparation and measurement framework](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/specdec_bench)

NVIDIA's [llama.cpp SPEED client](https://github.com/ggml-org/llama.cpp/blob/5320c87ff0d994845b44ce7976f10055ec697447/tools/server/bench/speed-bench/speed_bench.py) uses server-native decode timings. The vLLM client divides each conversation's output token count by its engine decode time and reports the arithmetic mean of the 80 rates as `mean_engine_decode_tok_s` in `summary.json`.

Start vLLM with `--enable-per-request-metrics`.

```powershell
uv run --no-project --python cpython-3.13-windows-x86_64 --with pyarrow python benchmarks/reference/prepare_speed.py --directory benchmarks/results/speed-data
python benchmarks/reference/run_speed.py --coding benchmarks/results/speed-data/coding.json --output benchmarks/results/speed --model Qwen/Qwen3.8-Flash-Next
```

## AA-AgentPerf-local

The [AA-AgentPerf-local](https://github.com/ArtificialAnalysis/aa-agentperf-local/tree/70e1b996e05f) `agentperf-default-v1` replay runs eight tasks and 168 turns with recorded output lengths. Use a context of at least 65,536 tokens. Start each preset with an empty prefix cache and use the same cache namespace.

```powershell
$ApiBase = "http://127.0.0.1:8000/v1"
$ModelId = "Qwen/Qwen3.8-Flash-Next"
$namespace = "7 2 7 3 5 3 8 6 9 2 8 8 3 1 3 9 0 4 5 3 5 9 1 3 6 6 1 6 2 4 2 8"
git clone https://github.com/ArtificialAnalysis/aa-agentperf-local.git benchmarks/results/aa-agentperf-local
git -C benchmarks/results/aa-agentperf-local checkout 70e1b996e05f
uv run --project benchmarks/results/aa-agentperf-local agentperf-local run --replay agentperf-default-v1 --base-url $ApiBase --model $ModelId --client python --tool-choice none --no-power --no-progress --cache-namespace $namespace --output-dir benchmarks/results/agentperf
```

Completion time in seconds is `measured_duration_ms / 1000` from `summary.json`.
