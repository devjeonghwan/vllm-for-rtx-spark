"""Launch, observe and stop one local inference server."""
from collections import deque
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import threading
import time

from .job import Job

DRAIN_SECONDS = 30
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TELEMETRY_ACCESS = re.compile(r'"GET /monitor/api/(?:state|session|requests/\d+) HTTP/[\d.]+" 200\b')


def endpoint(profile):
    host = str(profile.get("host") or "127.0.0.1")
    if host in ("0.0.0.0", "localhost"):
        host = "127.0.0.1"
    if host == "::":
        host = "::1"
    if host not in ("127.0.0.1", "::1"):
        raise ValueError("Desktop monitoring requires a loopback-accessible server.")
    return host, int(profile["port"])


def api_url(address):
    host, port = address
    return f"http://[{host}]:{port}/v1" if ":" in host else f"http://{host}:{port}/v1"


def request(address, path, token="", *, method="GET", timeout=1.0):
    connection = http.client.HTTPConnection(*address, timeout=timeout)
    try:
        connection.request(method, "/monitor/api/" + path,
                           headers={"X-Monitor-Token": token} if token else {})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Monitor {path}: HTTP {response.status}")
        return json.loads(response.read())
    finally:
        connection.close()


def session_id(address):
    result = request(address, "session", timeout=0.4)
    if not isinstance(result, dict) or result.get("protocol") != 1 or "session" not in result:
        raise ValueError("This port does not belong to a compatible RTX Spark Monitor.")
    return result["session"]


def available(address):
    family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(address)
        except OSError as exc:
            raise ValueError(f"Port {address[1]} is already in use. Stop its owner or select another port.") from exc


class Server:
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.RLock()
        self.logs = deque(maxlen=250)
        self.state = "stopped"
        self.error = ""
        self.profile = self.address = self.proc = self.thread = None
        self.token = ""
        self.metrics = {}
        self.stop_event = threading.Event()
        self.external = None
        self.next_probe = 0.0

    def start(self, profile, launch):
        with self.lock:
            if self.state in ("running", "starting", "stopping"):
                raise ValueError("Stop the current server before starting another profile.")
            model, config, environment = launch
            address = endpoint(profile)
            available(address)
            token = secrets.token_hex(32)
            job = Job()
            env = dict(os.environ, **environment)
            env.update(RTX_SPARK_MONITOR_JOB=job.name, RTX_SPARK_MONITOR_TOKEN=token,
                       PYTHONUTF8="1", PYTHONIOENCODING="utf-8", NO_COLOR="1")
            cmd = [sys.executable, "-u", "-m", "spark_monitor.worker", "serve", model,
                   "--config", config, "--monitor", "--shutdown-timeout", str(DRAIN_SECONDS)]
            try:
                proc = subprocess.Popen(cmd, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
            except BaseException:
                job.close()
                raise
            self.profile, self.address, self.proc = profile["id"], address, proc
            self.state, self.error, self.metrics, self.token = "starting", "", {}, token
            self.external = None
            self.logs.clear()
            self.stop_event = threading.Event()
            self.thread = threading.Thread(target=self._watch, args=(proc, job, self.stop_event), daemon=True)
            self.thread.start()

    def _read_output(self, pipe):
        with pipe:
            for raw in pipe:
                line = ANSI.sub("", raw.decode("utf-8", "replace").rstrip())
                if line and not TELEMETRY_ACCESS.search(line):
                    with self.lock:
                        self.logs.append(line[:4000])

    def _watch(self, proc, job, stop_event):
        reader = threading.Thread(target=self._read_output, args=(proc.stdout,), daemon=True)
        reader.start()
        verified = False
        try:
            identity = hashlib.sha256(self.token.encode()).hexdigest()
            while proc.poll() is None and not stop_event.is_set():
                try:
                    if not verified:
                        verified = session_id(self.address) == identity
                    if verified:
                        metrics = request(self.address, "state", self.token)
                        with self.lock:
                            self.metrics = metrics
                            if metrics.get("status") == "error":
                                raise RuntimeError("The inference engine reported an error. See the server log.")
                            if not stop_event.is_set():
                                self.state = "running"
                except (OSError, ValueError, http.client.HTTPException):
                    verified = False
                stop_event.wait(0.85)
            if stop_event.is_set() and proc.poll() is None:
                try:
                    if session_id(self.address) == identity:
                        request(self.address, "stop", self.token, method="POST")
                        proc.wait(timeout=DRAIN_SECONDS + 10)
                except (OSError, ValueError, http.client.HTTPException, subprocess.TimeoutExpired):
                    pass
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
        finally:
            job.close()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()  # The owned venv redirector, if still exiting.
                proc.wait()
            reader.join(2)
            with self.lock:
                if not stop_event.is_set() and not self.error:
                    self.error = f"Server exited (code {proc.returncode}). See the server log."
                self.state = "failed" if self.error else "stopped"
                self.proc = None
                self.metrics = {}
                self.next_probe = 0.0

    def stop(self):
        with self.lock:
            if self.proc is None:
                raise ValueError("There is no server launched by this Monitor to stop.")
            self.state = "stopping"
            self.stop_event.set()
            return self.thread

    def snapshot(self, selected):
        with self.lock:
            if not self.proc and selected.get("problem"):
                return ({"state": "stopped", "api_url": "", "error": selected["problem"],
                         "profile": None}, {}, list(self.logs))
            address = self.address if self.proc else endpoint(selected)
            idle = self.proc is None
            if idle and (address != self.external or time.monotonic() >= self.next_probe):
                self.external = address
                self.next_probe = time.monotonic() + 2
                try:
                    identity = session_id(address)
                    self.metrics = request(address, "state") if identity is None else {}
                    self.state = "external"
                    self.error = "" if identity is None else "This server belongs to another Monitor."
                except (OSError, ValueError, http.client.HTTPException) as exc:
                    if self.state in ("external", "occupied"):
                        self.state = "stopped"
                        self.error = ""
                    # A bound port may host another app or a manually launched
                    # vLLM without telemetry. Keep its controls unavailable.
                    if not isinstance(exc, ConnectionRefusedError):
                        try:
                            available(address)
                        except ValueError as conflict:
                            self.state, self.error = "occupied", str(conflict)
                    self.metrics = {}
            return ({"state": self.state, "api_url": api_url(address), "error": self.error,
                     "profile": self.profile if self.proc else None}, self.metrics, list(self.logs))

    def detail(self, key):
        with self.lock:
            if self.state == "running":
                address, token = self.address, self.token
            elif self.state == "external":
                address, token = self.external, ""
            else:
                raise ValueError("Server is offline.")
        return request(address, f"requests/{int(key)}", token)

    def close(self):
        with self.lock:
            thread = self.stop() if self.proc is not None else None
        if thread:
            thread.join()
