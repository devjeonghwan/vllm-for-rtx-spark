"""Qwen3.8 configuration with the FP8 drafter and two-stage head by default."""

import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from threading import Lock

from ...optimizations import Option, resolve_options, validate_options
from ...optimizations.backends import CUTE_MODE, CSF_BACKEND
from ...optimizations.compilation import BREAKABLE_CUDAGRAPH
from .kernel_options import OPTIONS as KERNEL_OPTIONS, normalize_options

ARCHITECTURES = ("Qwen4ExpForConditionalGeneration",)
# vLLM already supplies this architecture; do not replace its model class.
MODEL_CLASSES = {}
_head2_projection = {}
_depth_projection = None
_depth_lock = Lock()
_log = logging.getLogger("vllm.rtx_spark")


def matches(arguments):
    from ...runtime.vllm import get_adapter

    return "qwen3.8-flash-next-fp4-local" in get_adapter().model_name(arguments).lower()


def _validate_options(options, arguments=None):
    resolved = normalize_options(arguments, resolve_options(options, OPTIONS))
    validate_options(None, resolved, OPTIONS)
    if "dflash2_verify_cost_us" in resolved:
        from .verification_budget import parse_costs

        parse_costs(resolved["dflash2_verify_cost_us"])
        if not resolved["dflash2_confidence_budget"]:
            raise ValueError("dflash2_verify_cost_us requires dflash2_confidence_budget")
    if resolved["dflash2_confidence_budget"] and not resolved.get("dflash2_verify_cost_us"):
        raise ValueError("dflash2_confidence_budget requires dflash2_verify_cost_us")
    head = resolved["dflash2_sampled_c1_head"]
    if head not in ("inherit", "full"):
        raise ValueError("dflash2_sampled_c1_head must be inherit or full")
    if head == "full" and not resolved.get("dual_draft_cache"):
        raise ValueError("dflash2_sampled_c1_head: full requires the DFlash2 + MTP shared proposal head")
    if head == "full" and resolved.get("dflash2_selector_top_k", 32) != 32:
        raise ValueError("dflash2_sampled_c1_head: full requires dflash2_selector_top_k: 32")
    if resolved["dflash2_native_batch_queries"] and not resolved["dflash2_scheduled_tail"]:
        raise ValueError("dflash2_native_batch_queries requires dflash2_scheduled_tail")
    if resolved["dflash2_greedy_deep_c16"] and not resolved["dflash2_native_batch_queries"]:
        raise ValueError("DFlash2 16-request verification requires dflash2_native_batch_queries")
    if resolved["dflash2_adaptive_greedy_batches"] and not resolved["dflash2_native_batch_queries"]:
        raise ValueError("dflash2_adaptive_greedy_batches requires dflash2_native_batch_queries")
    if resolved["dflash2_fp8_batched_queries"] and not resolved["dflash2_fp8_linears"]:
        raise ValueError("dflash2_fp8_batched_queries requires dflash2_fp8_linears")
    if "dflash2_selector_top_k" in resolved and resolved["dflash2_selector_top_k"] not in (16, 32):
        raise ValueError("dflash2_selector_top_k must be 16 or 32")
    if "dflash2_sampled_c1_query_cost_us" in resolved:
        from .verification_budget import parse_costs

        sampled = parse_costs(resolved["dflash2_sampled_c1_query_cost_us"])
        if not resolved["dflash2_native_batch_queries"] or tuple(width for width, _ in sampled) != (3, 7):
            raise ValueError("dflash2_sampled_c1_query_cost_us requires native batch queries and costs for 3 and 7")
    if resolved["target_masked_bf16_head"] and not resolved["target_lossless_bf16_head"]:
        raise ValueError("target_masked_bf16_head requires target_lossless_bf16_head")
    _head2_settings(resolved)
    return resolved


def _validate_draft_depths(arguments, options):
    if "draft_min_depth" not in options and "draft_max_depth" not in options:
        return
    from ...runtime.vllm import get_adapter

    maximum = get_adapter().speculative_tokens(arguments)
    for key in ("draft_min_depth", "draft_max_depth"):
        if key in options:
            if options[key] < 1:
                raise ValueError(f"rtx_spark.{key} must be at least 1")
            if isinstance(maximum, int) and options[key] > maximum:
                raise ValueError(f"rtx_spark.{key} exceeds speculative_config.num_speculative_tokens")
    if "draft_max_depth" in options and options.get("draft_min_depth", 1) > options["draft_max_depth"]:
        raise ValueError("draft_min_depth exceeds draft_max_depth")


def _validate_depth_option(arguments, value):
    if value < 1:
        raise ValueError("MTP draft depth must be at least 1")
    if arguments is not None:
        from ...runtime.vllm import get_adapter

        options = resolve_options(get_adapter().integration_options(arguments), OPTIONS)
        _validate_draft_depths(arguments, options)


def _configure_draft_depths(options):
    # The projected path and the process environment are one piece of state.
    with _depth_lock:
        _publish_draft_depths(options)


def _publish_draft_depths(options):
    from ...runtime import cache_root, resources_root

    global _depth_projection
    source = os.environ.get("MBX_DEPTH_CFG")
    if _depth_projection is not None and source == _depth_projection[1]:
        source = _depth_projection[0]
    source = source or str(resources_root() / "recipes/qwen3_8_flash_next/mtp-depth.json")
    policy = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(policy, dict):
        raise ValueError("MTP depth policy must be a JSON object: " + source)
    for bound in ("min", "max"):
        key = "draft_" + bound + "_depth"
        if key in options:
            policy[bound] = options[key]
    if "draft_max_depth" in options and policy.get("min", 3) > policy["max"]:
        raise ValueError("MTP policy minimum exceeds draft_max_depth")
    payload = (json.dumps(policy, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    directory = (cache_root() / "recipe-configs").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / ("qwen3_8_flash_next-mtp-" + digest + ".json")

    def verify():
        if destination.read_bytes() != payload:
            raise RuntimeError("Cached MTP policy has changed: " + str(destination))

    if destination.exists():
        verify()
    else:
        # Publish a complete file before making its path visible to workers.
        # Windows rename refuses an existing destination; racing identical
        # policies reuse that immutable file rather than editing it in place.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=directory, prefix=".mtp-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                temporary.rename(destination)
            except FileExistsError:
                verify()
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    # Explicit YAML takes precedence; an omitted option never changes this env.
    os.environ["MBX_DEPTH_CFG"] = str(destination)
    _depth_projection = (source, str(destination))
    _log.info("RTX Spark MTP policy=%s (source=%s, min=%s, max=%s)",
              destination, source, policy.get("min", 3), policy.get("max", "engine limit"))


def _apply_draft_fp8(arguments, enabled):
    os.environ["MBX_DRAFT_FP8"] = "1" if enabled else "0"


def _apply_ple_buffered(arguments, enabled):
    os.environ["MBX_PLE_NVME_BUFFERED"] = "1" if enabled else "0"


def _apply_greedy_verify(arguments, enabled):
    os.environ["MBX_GREEDY_VERIFY"] = "1" if enabled else "0"


def _validate_head2_option(arguments, enabled):
    if arguments is not None:
        from ...runtime.vllm import get_adapter

        _head2_settings(resolve_options(get_adapter().integration_options(arguments), OPTIONS))


def _apply_draft_head2(arguments, enabled):
    from ...runtime.vllm import get_adapter

    supplied = get_adapter().integration_options(arguments)
    resolved = resolve_options(supplied, OPTIONS)
    settings, sources = _head2_settings(resolved)
    if not enabled:
        original = _head2_environment("MBX_DRAFT_HEAD2")
        os.environ.pop("MBX_DRAFT_HEAD2", None)
        _head2_projection["MBX_DRAFT_HEAD2"] = (original, None)
        return
    environment = {"draft_head2_basis": "MBX_DRAFT_HEAD2", "draft_head2_k": "MBX_DRAFT_HEAD2_K",
                   "draft_head2_scorer": "MBX_DRAFT_HEAD2_SCORER"}
    for key, name in environment.items():
        original = _head2_environment(name)
        os.environ[name] = str(settings[key])
        _head2_projection[name] = (original, str(settings[key]))
    # Freeze environment/default resolution for serialized/spawned configuration.
    additional = arguments.additional_config or {}
    arguments.additional_config = dict(additional, rtx_spark=dict(resolved, **settings))
    if hasattr(arguments, "_rtx_spark_config_sources"):
        arguments._rtx_spark_config_sources["head2"] = sources
    _log.info("RTX Spark HEAD2=%s; sources=%s", settings, sources)


def _head2_environment(name):
    current = os.environ.get(name)
    previous = _head2_projection.get(name)
    return previous[0] if previous is not None and current == previous[1] else current


def _head2_settings(options):
    from ...runtime import resources_root

    names = ("draft_head2_basis", "draft_head2_k", "draft_head2_scorer")
    if not options.get("draft_head2", True):
        if any(name in options for name in names):
            raise ValueError("HEAD2 settings conflict with rtx_spark.draft_head2=false")
        return {}, {}
    defaults = (str(resources_root() / "recipes/qwen3_8_flash_next/qwen3.8-head2.basis.pt"), 2048, "fp8")
    environment = ("MBX_DRAFT_HEAD2", "MBX_DRAFT_HEAD2_K", "MBX_DRAFT_HEAD2_SCORER")
    settings, sources = {}, {}
    for key, name, default in zip(names, environment, defaults):
        external = _head2_environment(name)
        value = options[key] if key in options else external if external is not None else default
        sources[key] = "config" if key in options else name if external is not None else "recipe default"
        if key == "draft_head2_k":
            if isinstance(value, str):
                try:
                    value = int(value)
                except ValueError:
                    raise ValueError("HEAD2 candidate count must be a positive integer") from None
            if type(value) is not int or value < 1:
                raise ValueError("HEAD2 candidate count must be a positive integer")
        elif key == "draft_head2_scorer":
            if value not in ("fp8", "fp4"):
                raise ValueError("HEAD2 scorer must be fp8 or fp4")
        else:
            if not value or not Path(value).expanduser().is_file():
                raise ValueError("HEAD2 basis file does not exist: " + str(value))
            value = str(Path(value).expanduser().resolve())
        settings[key] = value
    return settings, sources


OPTIONS = (
    BREAKABLE_CUDAGRAPH,
    Option("dual_draft_cache", bool),
    # Omission preserves a caller's external policy; the bundled policy is min3.
    Option("draft_min_depth", int, validate=_validate_depth_option),
    Option("draft_max_depth", int, validate=_validate_depth_option),
    # Omitting this option preserves an external choice. The DLL defaults to direct reads.
    Option("ple_buffered", bool, apply=_apply_ple_buffered),
    Option("greedy_verify", bool, apply=_apply_greedy_verify),
    CUTE_MODE,
    CSF_BACKEND,
    Option("draft_fp8", bool, True, apply=_apply_draft_fp8),
    Option("draft_head2", bool, True, apply=_apply_draft_head2, validate=_validate_head2_option),
    Option("draft_head2_basis", str),
    Option("draft_head2_k", int),
    Option("draft_head2_scorer", str),
    Option("dflash2_nvfp4_head", bool, False),
    Option("dflash2_gpu_head_fingerprint", bool, True),
    Option("dflash2_fp8_linears", bool, False),
    Option("dflash2_fp8_batched_queries", bool, False),
    Option("dflash2_selector_top_k", int),
    Option("dflash2_json_draft", bool, False),
    Option("dflash2_sampled_c1_query_cost_us", dict),
    Option("dflash2_scheduled_tail", bool, False),
    Option("dflash2_native_batch_queries", bool, False),
    Option("dflash2_sampled_c1_head", str, "inherit"),
    Option("dflash2_greedy_deep_c16", bool, False),
    Option("dflash2_adaptive_greedy_batches", bool, False),
    Option("short_prefill_burst", bool, False),
    Option("parallel_chat_tokenization", bool, False),
    Option("dflash2_verify_cost_us", dict),
    Option("dflash2_confidence_budget", bool, False),
    Option("target_lossless_bf16_head", bool, False),
    Option("target_masked_bf16_head", bool, False),
    *KERNEL_OPTIONS,
    Option("gdn_single_request_commit", bool, False),
    Option("gdn_defer_inplace_commit", bool, False),
)


def _prepare_environment():
    from ...runtime import cache_root, resources_root

    root = resources_root()
    defaults = {
        "MBX_LOADER_PREPARE": "0", "MBX_PLE_MMAP": "1", "MBX_PLE_MMAP_MODE": "nvme",
        "MBX_PLE_ASYNC": "1", "MBX_PLE_ASYNC_MAX": "32768", "MBX_PLE_NVME_THREADS": "4",
        "MBX_PLE_QD": "256", "MBX_PLE_ASYNC_PREFETCH": "1", "MBX_PLE_MMAP_PREWARM": "0",
        "MBX_LOADER_EMPTY_CACHE": "1", "MBX_PLE_PREFILL_CKPT": "1", "MBX_DEPTH_SYNCFREE": "1",
        "VLLM_GDN_DECODE_KERNEL": "cuda", "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD": "0",
        "MBX_CSF_VISUAL_BF16": "0", "MBX_OPT_QUANT_HC_DOWN": "0",
        "VLLM_DISABLED_KERNELS": "FlashInferCutedslMxfp8LinearKernel,FlashInferTrtllmMxfp8LinearKernel,DeepGemmMxfp8BmmLinearKernel,HummingMxfp8LinearKernel",
        "VLLM_MARLIN_USE_ATOMIC_ADD": "1",
    }
    paths = {
        "MBX_PLE_LIB": root / "native/mbx_ple_nvme.dll",
        "MBX_PLE_ASYNC_LIB": root / "native/mbx_ple_async.dll",
        "MBX_DEPTH_LIB": root / "native/mbx_mtp.dll",
        "MBX_DEPTH_CFG": root / "recipes/qwen3_8_flash_next/mtp-depth.json",
        "MBX_DEPTH_STATS": cache_root() / "depth-stats.json",
        "MBX_DEPTH_STEPTIME": cache_root() / "depth-steptime.json",
        "MBX_PLE_NVME_DIR": cache_root() / "ple-nvme",
    }
    for name, value in {**defaults, **paths}.items():
        os.environ.setdefault(name, str(value))


def prepare(args, options):
    """Prepare Qwen's environment before declared optimization callbacks run."""
    options = _validate_options(options, args)
    _validate_draft_depths(args, options)
    from ...runtime.bootstrap import initialize
    from ...runtime.vllm import get_adapter

    initialize()
    _prepare_environment()
    args.additional_config = dict(getattr(args, "additional_config", None) or {}, rtx_spark=options)
    if "draft_min_depth" in options or "draft_max_depth" in options:
        _configure_draft_depths(options)
        if hasattr(args, "_rtx_spark_config_sources"):
            args._rtx_spark_config_sources["depth_policy"] = _depth_projection[0]
            for bound in ("min", "max"):
                if f"draft_{bound}_depth" in options:
                    args._rtx_spark_config_sources[f"depth_{bound}"] = "config"
    else:
        _log.info("RTX Spark MTP policy=%s (environment or recipe default)", os.environ["MBX_DEPTH_CFG"])
    get_adapter().wrap_hf_overrides(args, TargetAndDraftOverrides)


def _validate_dflash_config(config, enabled, name):
    if not enabled:
        return
    speculative = config.speculative_config
    draft = getattr(speculative, "draft_model_config", None)
    draft_hf = getattr(draft, "hf_config", None)
    target_hf = getattr(config.model_config, "hf_config", None)
    if (getattr(speculative, "method", None) != "dflash"
            or "DFlash2DraftModel" not in (getattr(draft_hf, "architectures", None) or ())
            or "Qwen4ExpForConditionalGeneration" not in (getattr(target_hf, "architectures", None) or ())):
        raise ValueError(f"{name} requires the Qwen4Exp target and DFlash2 draft")
    parallel = config.parallel_config
    if any(getattr(parallel, name) != 1 for name in (
            "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
            "prefill_context_parallel_size", "decode_context_parallel_size")):
        raise ValueError(f"{name} supports TP1/PP1/DP1/CP1")


def validate(config, options):
    resolved = _validate_options(options, config)
    _validate_draft_depths(config, resolved)
    speculative = getattr(config, "speculative_config", None)
    adaptive_batches = resolved["dflash2_adaptive_greedy_batches"]
    if resolved["dflash2_greedy_deep_c16"] or adaptive_batches:
        _validate_dflash_config(config, True, "DFlash2 greedy batch verification")
        schedule = speculative.num_speculative_tokens_per_batch_size or ()
        if (not config.use_v2_model_runner or config.parallel_config.use_ubatching
                or config.scheduler_config.max_num_seqs != 16 or speculative.num_speculative_tokens != 7
                or speculative.enable_adaptive_verification or config.lora_config is not None
                or not any(start <= 16 <= end and width == 3 for start, end, width in schedule)):
            raise ValueError("DFlash2 16-request verification requires V2, 16 slots, native K7/K3 "
                             "and fixed query graphs without microbatching or LoRA")
        if adaptive_batches and (not config.compilation_config.cudagraph_mode.has_full_cudagraphs()
                or any(not any(start <= n <= end and width == 7 for start, end, width in schedule)
                       for n in range(2, 8))):
            raise ValueError("dflash2_adaptive_greedy_batches requires full decode graphs and K7 for batches 2–7")
    if resolved["dflash2_sampled_c1_head"] == "full":
        _validate_dflash_config(config, True, "dflash2_sampled_c1_head")
        if "dflash2_selector_top_k" not in resolved:
            checkpoint = speculative.draft_model_config.hf_config.dflash_config
            if int(checkpoint["selector_top_k"]) != 32:
                raise ValueError("dflash2_sampled_c1_head: full requires dflash2_selector_top_k: 32 "
                                 "when the draft checkpoint has a different selector_top_k")
    costs = resolved.get("dflash2_verify_cost_us")
    if costs:
        _validate_dflash_config(config, True, "dflash2_verify_cost_us")
        if (speculative.num_speculative_tokens != 7
                or speculative.enable_adaptive_verification or not speculative.uses_dynamic_speculative_decoding()):
            raise ValueError("dflash2_verify_cost_us requires dynamic DFlash2 K7 with fixed query graphs")
        schedule = speculative.num_speculative_tokens_per_batch_size
        if any(width != 7 for start, end, width in schedule if start <= 1 <= end):
            raise ValueError("dflash2_verify_cost_us requires single-stream width 7 in the base schedule")
    _validate_dflash_config(config, resolved["dflash2_fp8_linears"], "dflash2_fp8_linears")
    for key in ("dflash2_selector_top_k", "dflash2_json_draft", "dflash2_sampled_c1_query_cost_us"):
        if resolved.get(key):
            _validate_dflash_config(config, True, key)
    if options.get("model") == "qwen3.8-flash-next":
        from ...runtime.vllm import get_adapter

        if get_adapter().tensor_parallel_size(config) != 1:
            raise NotImplementedError("Qwen3.8 on RTX Spark is currently tested with TP1")
    # VllmConfig can also arrive from callers that never prepared EngineArgs.
    additional = getattr(config, "additional_config", None) or {}
    config.additional_config = dict(additional, rtx_spark=resolved)


class TargetAndDraftOverrides:
    """Picklable equivalent of the recipe's target+draft YaRN transform."""

    def __init__(self, overrides):
        self.overrides = copy.deepcopy(overrides)

    def __call__(self, config):
        # External BF16 DFlash2: retain its trained default RoPE.
        if "DFlash2DraftModel" in (getattr(config, "architectures", None) or ()):
            return config
        text = getattr(config, "text_config", None)
        if text is None:
            if not hasattr(config, "num_attention_heads"):
                return config
            text = config
        fields = copy.deepcopy(self.overrides.get("text_config", {}))
        text.update(fields)
        for name, value in self.overrides.items():
            if name != "text_config":
                setattr(config, name, copy.deepcopy(value))
        return config
