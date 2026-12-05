"""Resolve release YAML presets and their pinned, shared Hugging Face checkpoints."""

import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading

import yaml


QWEN = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
GEMMA = "RedHatAI/gemma-4-12B-it-FP8-Dynamic"
TARGETS = {
    "qwen3.8-flash-next": (QWEN, "Qwen3.8-Flash-Next FP4"),
    "gemma4-12b-fp8": (GEMMA, "Gemma 4 12B FP8"),
}
MODEL_TYPES = {QWEN: "qwen4_exp", GEMMA: "gemma4_unified"}
NAMES = {
    "gpu-96gb-dflash2-mtp": "DFlash2 + MTP (default)",
    "gpu-96gb-dflash2-mtp-performance": "DFlash2 + MTP (performance)",
    "gpu-96gb-fast-mtp": "FAST MTP",
    "text": "Text",
}
# Additional free space in the README for the first Qwen startup.
PLE_RESERVE = 32_000_000_000
DEFAULT_STORAGE = Path(r"C:\models")


def size_text(size):
    if size < 1024:
        return f"{int(size)} B"
    if size < 1024 ** 2:
        return f"{size / 1024:,.1f} KiB"
    if size < 1024 ** 3:
        return f"{size / (1024 ** 2):,.1f} MiB"
    return f"{size / (1024 ** 3):,.2f} GiB"


def _volume(path):
    """Find a mounted ancestor even before creating the download directory."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _free(path):
    try:
        return shutil.disk_usage(_volume(path)).free
    except OSError:
        return None


def _snapshot(cache, repo, revision):
    return cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def _missing(directory, inventory, mbx):
    try:
        available = directory.is_dir()
    except OSError:
        available = False
    if not available:
        return dict(inventory)
    incomplete = {}
    for name, size in inventory.items():
        path = directory / name
        try:
            valid = path.is_file() and path.stat().st_size == size
            if valid and mbx and name.endswith(".safetensors"):
                # The MBX raw reader requires each shard to resolve inside its snapshot.
                valid = path.resolve().is_relative_to(directory)
        except OSError:
            valid = False
        if not valid:
            incomplete[name] = size
    return incomplete


def _validate_target(repo, directory):
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"The {repo} checkpoint has an unreadable config.json.") from exc
    if not isinstance(config, dict) or config.get("model_type") != MODEL_TYPES[repo]:
        raise ValueError(f"The selected folder does not contain a {repo} checkpoint.")


def _existing_ple_map(model, cache):
    """Find the file matching the MBX map key and mbx_t_ok2 extent."""
    if not cache.is_dir() or not any(cache.glob("map-" + "[0-9a-f]" * 12)):
        return None
    if os.environ.get("MBX_PLE_FP8_DIR"):
        return None
    model = Path(os.environ.get("MBX_PLE_MMAP_DIR") or model).resolve()
    try:
        with (model / "model.safetensors.index.json").open(encoding="utf-8") as stream:
            weights = json.load(stream)["weight_map"]
        planes = {}
        owners = set()
        for name, relative in weights.items():
            if ".ngram_embedding." not in name:
                continue
            match = re.fullmatch(r"(.*)ngram_embedding\.(?:shard_(\d+)\.(weight|weight_scale)|"
                                 r"nvfp4_shard_(\d+)\.(packed|scales))", name)
            if match:
                owner, shard, plane, nv_shard, nv_plane = match.groups()
                key = (int(shard or nv_shard), (plane or nv_plane) in ("weight_scale", "scales"))
                owners.add(owner)
                planes[key] = (name, relative)
        if len(owners) != 1 or not planes or len(planes) % 2:
            return None
        signature = [os.path.realpath(model)]
        shapes = {}
        headers = {}
        for shard in range(len(planes) // 2):
            for scales in (False, True):
                name, relative = planes[shard, scales]
                path = (model / relative).resolve()
                if not path.is_relative_to(model):
                    return None
                if path not in headers:
                    with path.open("rb") as stream:
                        length, = struct.unpack("<Q", stream.read(8))
                        if length > 100_000_000:
                            return None
                        headers[path] = (8 + length, json.loads(stream.read(length)), path.stat())
                base, header, stat = headers[path]
                rows, cols = header[name]["shape"]
                start, end = header[name]["data_offsets"]
                if end - start != rows * cols or shapes.setdefault(scales, (rows, cols)) != (rows, cols):
                    return None
                signature.append([path.name, base + start, rows, cols, stat.st_size, stat.st_mtime_ns])
        rows, packed = shapes[False]
        scale_rows, scales = shapes[True]
        if rows <= 0 or rows != scale_rows or not 0 < packed + scales <= 4096:
            return None
        rows_per_page = 4096 // max(96, packed + scales)
        total_rows = (len(planes) // 2) * rows
        extent = ((total_rows + rows_per_page - 1) // rows_per_page) * 4096
        tag = hashlib.sha1(json.dumps(signature).encode()).hexdigest()[:12]
        final = cache / ("map-" + tag)
        return final if final.is_file() and final.stat().st_size == extent else None
    except (OSError, ValueError, TypeError, KeyError, struct.error):
        return None


class Models:
    def __init__(self, config_root, data_dir):
        from huggingface_hub.constants import HF_HUB_CACHE

        self.config_root = Path(config_root).resolve()
        self.data_dir = Path(data_dir).resolve()
        self.settings_path = self.data_dir / "model-library.json"
        self.settings = (json.loads(self.settings_path.read_text(encoding="utf-8"))
                         if self.settings_path.exists() else {})
        self.hf_cache = Path(HF_HUB_CACHE).resolve()
        self.weights = json.loads(Path(__file__).with_name("weights.json").read_text(encoding="utf-8"))
        self._presets = {}
        self._config_files = None
        self._refresh()

    def _refresh(self):
        files = {}
        for path in sorted(self.config_root.rglob("*")):
            if path.suffix.lower() not in (".yaml", ".yml") or not path.is_file():
                continue
            stat = path.stat()
            files[path] = (stat.st_size, stat.st_mtime_ns)
        if files == self._config_files:
            return
        presets = {}
        for path in files:
            try:
                config = yaml.safe_load(path.read_text(encoding="utf-8"))
                profile = self._read_profile(path, config)
            except (yaml.YAMLError, UnicodeError, AttributeError, TypeError, ValueError):
                # An invalid user YAML cannot prevent the release presets from opening.
                continue
            if profile:
                presets[profile["id"]] = profile
        self._presets, self._config_files = presets, files

    @property
    def root(self):
        return Path(self.settings.get("root", DEFAULT_STORAGE))

    @property
    def ple_dir(self):
        if os.environ.get("MBX_PLE_NVME_DIR"):
            return Path(os.environ["MBX_PLE_NVME_DIR"]).resolve()
        if not self.settings.get("root") and os.environ.get("VLLM_RTX_SPARK_CACHE"):
            return Path(os.environ["VLLM_RTX_SPARK_CACHE"]).resolve() / "ple-nvme"
        return self.root / "ple-nvme"

    def _read_profile(self, path, config):
        if not isinstance(config, dict):
            return None
        config = {key.replace("_", "-"): value for key, value in config.items()}
        family = config.get("additional-config", {}).get("rtx_spark", {}).get("model", path.parent.name)
        if family not in TARGETS:
            return None
        repo, model = TARGETS[family]
        draft = config.get("speculative-config") or {}
        revision = self.weights[repo]["revision"]
        problem = ""
        if config.get("revision", revision) != revision or (repo == QWEN and config.get("revision")):
            problem = "This YAML's target revision is incompatible with the packaged checkpoint."
        if config.get("tokenizer") or config.get("tokenizer-revision", revision) != revision:
            problem = "This YAML requests a separate tokenizer. Select a profile using the target tokenizer."
        draft_repo = draft.get("model")
        if draft_repo and (draft_repo not in self.weights or
                           draft.get("revision") != self.weights[draft_repo]["revision"]):
            problem = "This YAML's draft checkpoint/revision is not in the model library."
        host = str(config.get("host") or "127.0.0.1").lower()
        port = config.get("port", 8000)
        if not str(port).isascii() or not str(port).isdecimal() or not 0 < int(port) <= 65535:
            port = None
            problem = "Select a YAML with a TCP port from 1 to 65535."
        else:
            port = int(port)
        if host not in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::"):
            problem = "Select a YAML that accepts connections on the local loopback interface."
        if any(config.get(k) for k in ("ssl-certfile", "ssl-keyfile", "uds", "grpc", "headless")):
            problem = "Desktop monitoring requires a plain HTTP vLLM server on a local TCP port."
        if (str(config.get("api-server-count", config.get("data-parallel-size", 1))) != "1"
                or config.get("disable-log-stats")):
            problem = "Desktop monitoring requires one API server with engine statistics enabled."
        return {
            "id": path.relative_to(self.config_root).as_posix(), "model": model,
            "repo": repo, "draft_repo": draft_repo, "name": NAMES.get(path.stem, path.stem),
            "yaml": str(path), "context": config.get("max-model-len"), "slots": config.get("max-num-seqs"),
            "host": host, "port": port,
            "served_model": config.get("served-model-name") or repo,
            "default": path.relative_to(self.config_root).as_posix() == "qwen3.8-flash-next/gpu-96gb-dflash2-mtp.yaml",
            "problem": problem,
        }

    def profiles(self):
        self._refresh()
        return sorted(self._presets.values(), key=lambda p: (p["repo"] != QWEN, not p["default"], p["id"]))

    def _profile(self, profile_id, *, require_compatible=True):
        self._refresh()
        try:
            profile = self._presets[profile_id]
        except KeyError:
            raise ValueError("Select an installed profile.") from None
        if require_compatible and profile["problem"]:
            raise ValueError(profile["problem"])
        return profile

    def _save(self, settings):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        temp = self.settings_path.with_suffix(".tmp")
        temp.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.settings_path)
        self.settings = settings

    def set_root(self, path):
        if not path or not Path(path).expanduser().is_absolute():
            raise ValueError("Select an absolute folder for model storage.")
        root = Path(path).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self._save({**self.settings, "root": str(root)})

    def import_model(self, profile_id, path):
        profile = self._profile(profile_id)
        repo = profile["repo"]
        directory = Path(path).expanduser().resolve()
        files = _missing(directory, self.weights[repo]["files"], repo == QWEN)
        if files:
            raise ValueError(f"Select the {repo} snapshot folder. Missing or incompatible: {next(iter(files))}.")
        _validate_target(repo, directory)
        key = self._key(repo)
        self._save({**self.settings, "imports": {**self.settings.get("imports", {}), key: str(directory)}})

    def _key(self, repo):
        return repo + "@" + self.weights[repo]["revision"]

    def _asset(self, repo, draft):
        revision = self.weights[repo]["revision"]
        inventory = self.weights[repo]["files"]
        cache = self.root
        managed = _snapshot(cache, repo, revision)
        candidates = [(managed, cache)]
        imported = self.settings.get("imports", {}).get(self._key(repo))
        if imported and not draft:
            candidates.insert(0, (Path(imported), None))
        # Old Monitor installations put the Hub layout one directory below storage.
        for hub in dict.fromkeys((cache / "hub", self.data_dir / "models" / "hub", self.hf_cache)):
            if hub != cache:
                candidates.append((_snapshot(hub, repo, revision), hub))
        for directory, hub in candidates:
            missing = _missing(directory, inventory, repo == QWEN)
            if not missing:
                return dict(repo=repo, revision=revision, path=directory, hub=hub, missing={})
            if directory == managed:
                managed_missing = missing
        return dict(repo=repo, revision=revision, path=managed, hub=cache, missing=managed_missing)

    def _assets(self, profile):
        assets = [self._asset(profile["repo"], False)]
        if profile["draft_repo"]:
            assets.append(self._asset(profile["draft_repo"], True))
        return assets

    def status(self, profile_id):
        profile = self._profile(profile_id, require_compatible=False)
        assets = [] if profile["problem"] else self._assets(profile)
        missing = [a["repo"] for a in assets if a["missing"]]
        download_bytes = sum(sum(a["missing"].values()) for a in assets)
        free = _free(self.root)
        reserve = PLE_RESERVE if profile["repo"] == QWEN else 0
        summary = profile["problem"] or ("Weights ready" if not missing else
                                         f"{size_text(download_bytes)} of model files to prepare: {', '.join(missing)}")
        ple_free = _free(self.ple_dir) if reserve else None
        if free is None or (reserve and ple_free is None):
            summary += ". Storage unavailable. Reconnect the drive or choose another storage folder."
        return {"ready": bool(assets) and not missing,
                "model_path": str(assets[0]["path"]) if assets and not assets[0]["missing"] else None,
                "missing": missing, "status": summary, "root": str(self.root), "free_bytes": free,
                "download_bytes": download_bytes, "ple_reserve_bytes": reserve, "ple_path": str(self.ple_dir),
                "ple_free_bytes": ple_free}

    def launch(self, profile_id):
        profile = self._profile(profile_id)
        assets = self._assets(profile)
        for asset in assets:
            if asset["missing"]:
                raise ValueError("Download the missing model files first: " + asset["repo"])
        _validate_target(profile["repo"], assets[0]["path"])
        self._check_space(profile, assets, 0)
        env = {"HF_HUB_OFFLINE": "1"}
        if profile["draft_repo"]:
            env["HF_HUB_CACHE"] = str(assets[1]["hub"])
        if profile["repo"] == QWEN:
            env["MBX_PLE_NVME_DIR"] = str(self.ple_dir)
        return str(assets[0]["path"]), profile["yaml"], env

    def _check_space(self, profile, assets, size):
        model_volume = _volume(self.root)
        ple_volume = _volume(self.ple_dir)
        if size > shutil.disk_usage(model_volume).free:
            raise OSError(f"Preparing the model needs {size_text(size)} free at {self.root}. Choose another drive.")
        if profile["repo"] == QWEN:
            free = shutil.disk_usage(ple_volume).free
            if model_volume.stat().st_dev == ple_volume.stat().st_dev:
                free -= size
            if not assets[0]["missing"] and (not size or free < PLE_RESERVE):
                self._reuse_legacy_ple_map(assets[0]["path"])
            if free < PLE_RESERVE and (assets[0]["missing"] or not _existing_ple_map(assets[0]["path"], self.ple_dir)):
                raise OSError(f"The Qwen PLE cache needs {size_text(PLE_RESERVE)} free at {self.ple_dir}"
                              " in addition to the model files.")

    def _reuse_legacy_ple_map(self, model):
        legacy = self.data_dir / "ple-nvme"
        destination = self.ple_dir
        if legacy == destination or not legacy.is_dir():
            return
        try:
            if legacy.stat().st_dev != _volume(destination).stat().st_dev:
                return
            source = _existing_ple_map(model, legacy)
            if source and not (destination / source.name).exists():
                destination.mkdir(parents=True, exist_ok=True)
                (destination / source.name).hardlink_to(source)
        except OSError:
            # Filesystems without hard links use the runtime's normal map builder.
            pass

    def download(self, profile_id, cancel_event, on_progress):
        profile = self._profile(profile_id)
        assets = self._assets(profile)
        size = sum(sum(a["missing"].values()) for a in assets)
        if not size:
            return self.status(profile_id)
        self._check_space(profile, assets, size)
        self.root.mkdir(parents=True, exist_ok=True)
        plan = [{"repo": a["repo"], "revision": a["revision"], "cache": str(a["hub"]),
                 "directory": str(a["path"]), "files": a["missing"]} for a in assets if a["missing"]]
        _run_download(plan, cancel_event, on_progress)
        result = self.status(profile_id)
        if not result["ready"]:
            raise OSError("Model download is incomplete. Retry to fetch the missing files.")
        return result


def _run_download(plan, cancel_event, on_progress):
    """Keep Hugging Face network and Rust transfers interruptible, including stalled connections."""
    if cancel_event.is_set():
        raise InterruptedError("Download cancelled.")
    storage = Path(plan[0]["cache"])
    # Killing an Xet transfer may leave a multi-GB temporary file. Only the worker writes here.
    with tempfile.TemporaryDirectory(prefix=".download-", dir=storage) as stage:
        _run_worker(plan, stage, cancel_event, on_progress)


def _run_worker(plan, stage, cancel_event, on_progress):
    with subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve()), "--download", stage],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_SYMLINKS": "1",
             "HF_XET_CACHE": os.environ.get("HF_XET_CACHE", str(Path(plan[0]["cache"]) / "xet"))},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), text=True, encoding="utf-8",
    ) as worker:
        output = queue.Queue()

        def read_progress():
            try:
                for line in worker.stdout:
                    output.put(line)
            finally:
                output.put(None)

        reader = threading.Thread(target=read_progress, daemon=True)
        reader.start()
        try:
            worker.stdin.write(json.dumps(plan) + "\n")
            worker.stdin.flush()
            while True:
                if cancel_event.is_set():
                    raise InterruptedError("Download cancelled. Download again to resume.")
                try:
                    line = output.get(timeout=0.2)
                except queue.Empty:
                    continue
                if line is None:
                    break
                message = json.loads(line)
                if "error" in message:
                    raise OSError(message["error"])
                on_progress(message["progress"], message["fraction"])
            if worker.wait() != 0:
                raise OSError("Model download stopped unexpectedly. Retry to resume.")
        finally:
            # The venv redirector can have a second Python process blocked inside the download.
            # EOF reaches that interpreter's watchdog before the redirector is reaped.
            worker.stdin.close()
            if worker.poll() is None:
                worker.kill()
            worker.wait()
            reader.join()


def _transfer(plan, stage, send):
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    total = sum(sum(a["files"].values()) for a in plan)
    done = 0
    for asset in plan:
        for name, size in asset["files"].items():
            def progress(n):
                current = done + min(max(int(n), 0), size)
                send({"progress": f"{asset['repo']} · {name} · {size_text(current)} / {size_text(total)}",
                      "fraction": current / total})

            class Progress(tqdm):
                def display(self, *args, **kwargs):
                    # Xet has separate network and reconstruction bars. Only report bytes of the file itself.
                    if self.unit == "B" and "downloading bytes" not in (self.desc or "").lower():
                        progress(self.n)

            progress(0)
            destination = Path(asset["directory"]) / name
            downloaded = hf_hub_download(asset["repo"], filename=name, revision=asset["revision"],
                                         cache_dir=stage, tqdm_class=Progress)
            downloaded = Path(downloaded)
            if downloaded.stat().st_size != size:
                raise OSError(f"The downloaded file has the wrong size: {name}. Retry the download.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            downloaded.replace(destination)
            done += size
    send({"progress": f"Completed {size_text(done)}", "fraction": 1.0})


def _download_worker():
    def send(obj):
        print(json.dumps(obj), flush=True)
    plan = json.loads(sys.stdin.readline())
    # The owner keeps stdin open. A closed pipe means Monitor has exited unexpectedly.
    def exit_with_parent():
        os.read(sys.stdin.fileno(), 1)
        os._exit(1)

    threading.Thread(target=exit_with_parent, daemon=True).start()
    try:
        _transfer(plan, sys.argv[2], send)
    except Exception as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code in (401, 403):
            error = "Hugging Face denied access. Check access to the model repository and retry."
        else:
            error = f"Download failed ({type(exc).__name__}). Check the connection and available disk space, then retry."
            if type(exc) is OSError:
                error = str(exc)
        send({"error": error})
        return 1
    return 0


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--download":
    sys.exit(_download_worker())
