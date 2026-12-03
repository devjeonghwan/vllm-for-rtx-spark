"""Share the selected Qwen proposer and cache policy with Windows spawn workers."""

import os


# EngineArgs selects the policy in the API process before vLLM builds the
# speculative config. EngineCore and GPU workers import this module on spawn.
_SPAWN_FLAG = "_VLLM_RTX_SPARK_DUAL_DRAFT_CACHE"
_enabled = os.environ.get(_SPAWN_FLAG) == "1"


def configure(selected: bool) -> None:
    global _enabled
    if selected:
        os.environ[_SPAWN_FLAG] = "1"
    else:
        os.environ.pop(_SPAWN_FLAG, None)
    _enabled = selected


def enabled() -> bool:
    return _enabled
