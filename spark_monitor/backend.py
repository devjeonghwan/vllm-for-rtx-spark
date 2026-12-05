"""Desktop commands over a private UTF-8 JSON-lines pipe."""
from collections.abc import Mapping
from contextlib import suppress
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from .models import Models, QWEN
from .server import Server


def machine_info():
    flags = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
             "text": True, "encoding": "utf-8", "errors": "replace", "timeout": 12}
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                 "--format=csv,noheader,nounits"], capture_output=True, check=True, **flags)
        cards = [line.rsplit(",", 3) for line in result.stdout.splitlines()]
        name, driver, memory, cap = next(row for row in cards if len(row) == 4 and row[2].strip().isdigit())
        gpu = f"{name.strip()} · driver {driver.strip()} · {int(memory) / 1024:g} GiB dedicated"
        if cap.strip() != "12.1":
            gpu += " (this build requires an RTX Spark with compute capability 12.1)"
    except (StopIteration, OSError, subprocess.SubprocessError):
        gpu = "GPU unavailable. Check the NVIDIA driver (CUDA 13.4 compatible)."
    try:
        powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        result = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command",
                                 "(Get-CimInstance Win32_PageFileUsage | Measure-Object AllocatedBaseSize -Sum).Sum"],
                                capture_output=True, check=True, **flags)
        pagefile = f"Page file {int(result.stdout.strip() or 0) / 1024:g} GiB allocated"
    except (ValueError, KeyError, OSError, subprocess.SubprocessError):
        pagefile = "Page file size unavailable"
    return gpu + " · " + pagefile


class Manager:
    def __init__(self, root, data_dir):
        self.models = Models(root / "configs", data_dir)
        self.profile = None
        self._refresh_profiles()
        self.selection_path = data_dir / "desktop-preset.txt"
        if self.selection_path.is_file():
            saved = self.selection_path.read_text(encoding="utf-8").strip()
            if saved in self.profiles:
                self.profile = saved
        self.server = Server(root)
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.download_state = {"state": "idle", "message": "", "progress": None}
        self.download_thread = self.restart_thread = None
        self.closing = False
        self.hardware = "Checking hardware…"
        threading.Thread(target=self._probe, daemon=True).start()

    def _probe(self):
        self.hardware = machine_info()

    def _refresh_profiles(self):
        self.profiles = {p["id"]: {**p, "label": p["name"]} for p in self.models.profiles()}
        if not self.profiles:
            raise ValueError("No supported profiles found in configs.")
        if self.profile not in self.profiles:
            self.profile = next(iter(self.profiles))

    def status(self):
        self._refresh_profiles()
        profile = self.profiles[self.profile]
        model = self.models.status(self.profile)
        server, metrics, logs = self.server.snapshot(profile)
        with self.lock:
            return {"profiles": list(self.profiles.values()), "profile": self.profile,
                    "model_ready": model["ready"], "model_dir": model["model_path"],
                    "model_summary": model["status"], "storage_dir": model["root"], "model": model,
                    "server": server, "metrics": metrics, "logs": logs,
                    "download": self.download_state.copy(),
                    "hardware": self.hardware + (" · Qwen recommends 96 GB GPU and a 96–128 GiB page file."
                                                 if profile["repo"] == QWEN else "")}

    def _start(self, selected):
        self.server.start(self.profiles[selected], self.models.launch(selected))

    def _download(self, selected, auto_start):
        def progress(message, fraction=None):
            with self.lock:
                self.download_state.update(message=message, progress=fraction)
        try:
            self.models.download(selected, self.cancel, progress)
            with self.lock:
                if auto_start and not self.closing and not self.cancel.is_set():
                    self._start(selected)
                self.download_state.update(state="idle", message="Weights ready.")
        except InterruptedError as exc:
            with self.lock:
                self.download_state.update(state="idle", message=str(exc))
        except Exception as exc:
            with self.lock:
                self.download_state.update(state="failed", message=str(exc))

    def _restart(self, selected, stopping):
        stopping.join()
        with self.lock:
            if self.closing:
                return
            try:
                self._start(selected)
            except Exception as exc:
                with self.server.lock:
                    self.server.state, self.server.error = "failed", str(exc)

    def dispatch(self, msg):
        if not isinstance(msg, Mapping):
            raise ValueError("Expected a Monitor command.")
        op = msg["op"]
        if op == "status":
            return self.status()
        if op == "detail":
            return self.server.detail(msg["key"])
        if op == "quit":
            self.close()
            return {}
        with self.lock:
            if op == "cancel":
                self.cancel.set()
                return {}
            if op == "stop":
                self.server.stop()
                return {}
            if self.download_state["state"] == "downloading" or (self.restart_thread and self.restart_thread.is_alive()):
                raise ValueError("Wait for the current operation to finish.")
            if op == "select":
                current, _, _ = self.server.snapshot(self.profiles[self.profile])
                if current["state"] in ("starting", "running", "stopping", "external"):
                    raise ValueError("Stop the server before changing the model or profile.")
                self._refresh_profiles()
                selected = msg["profile"]
                if selected not in self.profiles:
                    raise ValueError("Unknown profile.")
                self.selection_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.selection_path.with_suffix(".tmp")
                tmp.write_text(selected, encoding="utf-8")
                tmp.replace(self.selection_path)
                self.profile = selected
                self.download_state.update(state="idle", message="")
            elif op in ("storage", "import"):
                if self.server.proc and op == "storage":
                    raise ValueError("Stop the server before changing the storage directory.")
                if not msg.get("path"):
                    raise ValueError("Choose a directory.")
                if op == "storage":
                    self.models.set_root(msg["path"])
                else:
                    self.models.import_model(self.profile, msg["path"])
            elif op == "download":
                self.cancel = threading.Event()
                self.download_state.update(state="downloading", message="Checking local files…", progress=None)
                self.download_thread = threading.Thread(target=self._download,
                    args=(self.profile, msg.get("start") is True), daemon=True)
                self.download_thread.start()
            elif op == "start":
                self._start(self.profile)
            elif op == "restart":
                self.models.launch(self.profile)  # Validate weights before stopping the serving model.
                self.restart_thread = threading.Thread(target=self._restart,
                    args=(self.profile, self.server.stop()), daemon=True)
                self.restart_thread.start()
            else:
                raise ValueError("Unknown Monitor command.")
        return {}

    def close(self):
        with self.lock:
            self.closing = True
            self.cancel.set()
        self.server.close()
        for thread in (self.download_thread, self.restart_thread):
            if thread:
                thread.join()


def main():
    root = Path(__file__).resolve().parent.parent
    data = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "vllm-rtx-spark"
    manager = Manager(root, data)
    try:
        for line in sys.stdin:
            key = None
            try:
                msg = json.loads(line)
                key = msg.get("id")
                reply = {"id": key, "ok": True, "result": manager.dispatch(msg)}
            except Exception as exc:
                reply = {"id": key, "ok": False, "error": str(exc)}
            print(json.dumps(reply), flush=True)
            if reply["ok"] and msg["op"] == "quit":
                break
    finally:
        manager.close()


if __name__ == "__main__":
    with suppress(BrokenPipeError):
        main()
