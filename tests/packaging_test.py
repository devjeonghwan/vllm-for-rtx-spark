"""Release packaging includes one checked wheel and installation files only."""

from contextlib import contextmanager, redirect_stdout
import io
import hashlib
import json
from pathlib import Path
import re
import runpy
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
PACKAGER = runpy.run_path(ROOT / "scripts/package_release.py")

EXPECTED_BENCHMARKS = {
    "benchmarks/README.md",
    "benchmarks/requirements.txt",
    "benchmarks/reference/README.md",
    "benchmarks/reference/prepare_speed.py",
    "benchmarks/reference/run_speed.py",
    "benchmarks/sparkdash/quality.mjs",
    "benchmarks/sparkdash/run.mjs",
    "benchmarks/tests/test_throughput.py",
    "benchmarks/throughput/bench_continuation.py",
    "benchmarks/throughput/bench_prefix_quality.py",
    "benchmarks/throughput/bench_prefix_reuse.py",
    "benchmarks/throughput/prompts.json",
    "benchmarks/throughput/run.py",
    "benchmarks/throughput/run_tensorfold.py",
}


class InstallationPackagingTests(unittest.TestCase):
    def test_bundled_benchmark_docs_resolve_their_public_tools_and_results(self):
        bench = ROOT / "benchmarks"
        public = {bench / name for name in PACKAGER["BENCHMARK_SOURCE_FILES"]}
        for doc in [ROOT / "README.md", *sorted(path for path in public if path.suffix == ".md")]:
            body = doc.read_text(encoding="utf-8")
            targets = {ROOT / name for name in re.findall(
                r"\bbenchmarks/(?:reference|sparkdash|throughput)/[\w./-]+\.(?:py|mjs|json)\b", body)}
            for href in re.findall(r"\]\(([^\s)]+)\)", body):
                if not href.startswith(("#", "http:", "https:")):
                    targets.add((doc.parent / href.partition("#")[0]).resolve())
            for target in targets:
                if not target.is_relative_to(bench):
                    continue
                with self.subTest(doc=doc.relative_to(ROOT), target=target.relative_to(ROOT)):
                    self.assertTrue(target in public or target.is_dir() and any(
                        child.is_relative_to(target) for child in public))

    @contextmanager
    def prepared_release(self):
        parent = ROOT / ".build/installation-packaging-tests"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as directory:
            root = Path(directory)
            output = root / "dist"
            output.mkdir()
            files = {
                "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "sources.lock.json", "assets/vllm.png", "assets/monitor-screenshot.png",
                "configs/model/gpu.yaml", "requirements/constraints.txt", "scripts/install.ps1",
                "scripts/install-desktop.ps1", "spark_monitor/Monitor.ps1", "spark_monitor/MonitorWindow.cs",
                "spark_monitor/DesktopBridge.cs", "spark_monitor/MonitorTheme.cs", "spark_monitor/MonitorLayout.cs",
                "spark_monitor/MonitorShell.cs", "spark_monitor/monitor.ico", "spark_monitor/models.py", "spark_monitor/backend.py",
                "spark_monitor/__init__.py", "spark_monitor/weights.json", "spark_monitor/__pycache__/models.pyc",
                "patches/vllm/manifest.json",
                *EXPECTED_BENCHMARKS, "scripts/README.md", "tests/README.md",
                # Developer sources and private results are not installation inputs.
                "src/version.py", "third_party/vendor/source.cpp", "tests/private_test.py",
                "benchmarks/results.json", "research/private.txt",
                "benchmarks/run.py", "benchmarks/workloads.json", "benchmarks/test_run.py",
                "benchmarks/quick.py", "benchmarks/quick_workloads.json", "benchmarks/speed_coding.py",
                "benchmarks/speed_coding_cases.json", "benchmarks/speed_coding_full_cases.json",
                "benchmarks/results/raw.json", "benchmarks/.cache/state.json", "benchmarks/run.log", "benchmarks/p14-results.json",
                "benchmarks/reference/dataset.jsonl", "benchmarks/reference/unreviewed_client.py",
                "benchmarks/sparkdash/private-sweep.json",
                "benchmarks/throughput/qwen-competitive-p14-results.json",
            }
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")
            (root / "Install.cmd").write_bytes((ROOT / "Install.cmd").read_bytes())
            wheel = output / (PACKAGER["CORE_WHEEL_PREFIX"] + "cp313-cp313-win_arm64.whl")
            wheel.write_bytes(b"wheel fixture; checked by a mocked validator")
            version = dict(PACKAGER["_VERSION"], manifest_path=lambda: root / "patches/vllm/manifest.json")
            namespace = PACKAGER["main"].__globals__
            captures = []
            def capture_archive(path, entries):
                captures.append((path, entries))
                path.write_bytes(b"installation ZIP fixture")

            with patch.dict(namespace, ROOT=root, _VERSION=version,
                            archive=capture_archive), \
                    patch("subprocess.run") as checker, \
                    patch("zipfile.ZipFile", side_effect=AssertionError("CPU contracts must not create ZIPs")), \
                    patch("sys.argv", ["package_release.py", "--output", str(output)]):
                yield root, output, wheel, checker, captures

    def test_packages_desktop_installer_zip_and_existing_wheel(self):
        with self.prepared_release() as (root, output, wheel, checker, captures):
            build_info = output / "build-info.json"
            build_info.write_text("{}", encoding="utf-8")
            old_source = output / f"vllm-for-rtx-spark-{PACKAGER['VERSION']}-source.zip"
            old_source.write_bytes(b"preserve old release evidence")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(PACKAGER["main"](), 0)
            checker.assert_called_once_with(
                [PACKAGER["sys"].executable, str(root / "scripts/check_wheels.py"), str(wheel)],
                cwd=root, check=True,
            )
            self.assertEqual(len(captures), 1)
            destination, entries = captures[0]
            self.assertEqual(destination.name, f"vllm-for-rtx-spark-{PACKAGER['VERSION']}-win_arm64.zip")
            names = [name for _, name in entries]
            self.assertEqual(set(names), {
                "wheels/" + wheel.name, "manifest.json", "README.md", "LICENSE",
                "THIRD_PARTY_NOTICES.md", "sources.lock.json", "build-info.json", "assets/vllm.png", "assets/monitor-screenshot.png",
                "configs/model/gpu.yaml", "requirements/constraints.txt", "scripts/install.ps1",
                "Install.cmd", "scripts/install-desktop.ps1", "spark_monitor/Monitor.ps1", "spark_monitor/MonitorWindow.cs",
                "spark_monitor/DesktopBridge.cs", "spark_monitor/MonitorTheme.cs", "spark_monitor/MonitorLayout.cs",
                "spark_monitor/MonitorShell.cs", "spark_monitor/monitor.ico", "spark_monitor/models.py", "spark_monitor/backend.py",
                "spark_monitor/__init__.py", "spark_monitor/weights.json",
                *EXPECTED_BENCHMARKS, "scripts/README.md", "tests/README.md",
            })
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(path.is_file() for path, _ in entries))
            self.assertEqual(json.loads(stdout.getvalue())["artifacts"], ["Install.cmd", destination.name, wheel.name])
            cmd = (output / "Install.cmd").read_bytes()
            self.assertIn(f"$version = '{PACKAGER['VERSION']}'\r\n".encode(), cmd)
            self.assertNotIn(b"@PROJECT_VERSION@", cmd)
            self.assertIn(hashlib.sha256(destination.read_bytes()).hexdigest().encode(), cmd)
            self.assertEqual(old_source.read_bytes(), b"preserve old release evidence")
            self.assertEqual(wheel.read_bytes(), b"wheel fixture; checked by a mocked validator")

    def test_rejects_missing_benchmark_source_before_creating_archive(self):
        with self.prepared_release() as (root, _, _, _, captures):
            (root / "benchmarks/throughput/prompts.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, r"Missing public benchmark source: throughput/prompts\.json"):
                PACKAGER["main"]()
            self.assertEqual(captures, [])

    def test_requires_exactly_one_matching_wheel_before_packaging(self):
        with self.prepared_release() as (_, output, wheel, checker, captures):
            (output / "unrelated.whl").write_bytes(b"extra fixture")
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                PACKAGER["main"]()
            checker.assert_not_called()
            self.assertEqual(captures, [])
            self.assertTrue(wheel.is_file())

    def test_preserves_existing_installation_archive(self):
        with self.prepared_release() as (_, output, _, checker, captures):
            existing = output / f"vllm-for-rtx-spark-{PACKAGER['VERSION']}-win_arm64.zip"
            existing.write_bytes(b"existing installation fixture")
            with self.assertRaises(FileExistsError):
                PACKAGER["main"]()
            checker.assert_not_called()
            self.assertEqual(captures, [])
            self.assertEqual(existing.read_bytes(), b"existing installation fixture")


if __name__ == "__main__":
    unittest.main()
