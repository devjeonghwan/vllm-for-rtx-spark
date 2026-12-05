"""Lifecycle and ownership contracts for the Windows desktop manager."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_monitor.backend import Manager
from spark_monitor.server import Server


class LifecycleTests(unittest.TestCase):
    def test_profile_selection_waits_for_server_to_stop(self):
        with tempfile.TemporaryDirectory() as temp, patch("spark_monitor.backend.machine_info", return_value=""):
            manager = Manager(ROOT, Path(temp))
            first = manager.profile
            other = next(key for key in manager.profiles if key != first)
            with patch.object(manager.server, "snapshot") as snapshot:
                for state in ("starting", "running", "stopping", "external"):
                    with self.subTest(state=state):
                        snapshot.return_value = ({"state": state}, {}, [])
                        with self.assertRaisesRegex(ValueError, "Stop the server"):
                            manager.dispatch({"op": "select", "profile": other})
                        self.assertEqual(manager.profile, first)
                        self.assertFalse(manager.selection_path.exists())
                snapshot.return_value = ({"state": "stopped"}, {}, [])
                manager.dispatch({"op": "select", "profile": other})
                self.assertEqual(manager.selection_path.read_text(encoding="utf-8"), other)

    def test_external_server_is_observable_but_cannot_be_stopped_or_replaced(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                data = {"protocol": 1, "session": None} if self.path.endswith("/session") else {"model": "external"}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            try:
                profile = {"host": "127.0.0.1", "port": http.server_port, "id": "test.yaml"}
                server = Server(ROOT)
                state, metrics, _ = server.snapshot(profile)
                self.assertEqual(state["state"], "external")
                self.assertEqual(metrics["model"], "external")
                with self.assertRaisesRegex(ValueError, "launched by this Monitor"):
                    server.stop()
                if os.name == "nt":
                    with self.assertRaisesRegex(ValueError, "already in use"):
                        server.start(profile, ("weights", "config", {}))
                server.close()
                self.assertEqual(server.detail(1)["model"], "external")
            finally:
                http.shutdown()
                thread.join()

    @unittest.skipUnless(os.name == "nt", "Win32 process jobs")
    def test_closing_job_removes_worker_and_descendants(self):
        import psutil
        from spark_monitor.job import Job

        job = Job()
        worker = (
            "from spark_monitor.job import join\n"
            "import subprocess, sys, time\n"
            "join(sys.argv[1])\n"
            "sub = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "print(sub.pid, flush=True)\n"
            "time.sleep(30)\n"
        )
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        with subprocess.Popen([sys.executable, "-c", worker, job.name], cwd=ROOT,
                              env=env, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            try:
                child = psutil.Process(int(proc.stdout.readline()))
            finally:
                job.close()
            proc.wait(timeout=5)
            child.wait(timeout=5)
