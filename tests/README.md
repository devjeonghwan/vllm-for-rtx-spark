# Tests

Run from the repository root with native Windows ARM64 Python 3.13 and the project dependencies installed. Build tests also require CMake, Ninja and Git.

Point `VLLM_RTX_SPARK_SOURCE_DIR` to the [prepared vLLM source](../scripts/README.md), or leave it unset to skip source-dependent tests.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:VLLM_RTX_SPARK_SOURCE_DIR = (Resolve-Path .build/vllm-src).Path
python -I -X utf8 -B -m unittest discover -s tests -p '*_test.py'
```

With a local Qwen server running, use `python tests/smoke_api.py` to check the chat API at `http://127.0.0.1:8000`.
