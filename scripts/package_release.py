"""Package the release wheel and installation files in a Windows ARM64 ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
_VERSION = runpy.run_path(ROOT / "src/version.py")
VERSION = _VERSION["PROJECT_VERSION"]
WHEEL_VERSION = _VERSION["wheel_version"]()
CORE_WHEEL_PREFIX = "vllm-" + WHEEL_VERSION + "-"
BENCHMARK_SOURCE_FILES = (
    "README.md",
    "requirements.txt",
    "reference/README.md",
    "reference/prepare_speed.py",
    "reference/run_speed.py",
    "sparkdash/quality.mjs",
    "sparkdash/run.mjs",
    "tests/test_throughput.py",
    "throughput/bench_continuation.py",
    "throughput/bench_prefix_quality.py",
    "throughput/bench_prefix_reuse.py",
    "throughput/prompts.json",
    "throughput/run.py",
    "throughput/run_tensorfold.py",
)


def archive(output, entries):
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        with zipfile.ZipFile(staged, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as target:
            for path, relative in sorted(entries, key=lambda entry: entry[1]):
                target.write(path, relative)
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / VERSION)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    install_archive = output / f"vllm-for-rtx-spark-{VERSION}-win_arm64.zip"
    installer = output / "Install.cmd"
    for artifact in (install_archive, installer):
        if artifact.exists():
            raise FileExistsError("Release output already exists: " + artifact.name)
    wheels = sorted(output.glob("*.whl"))
    core = [path for path in wheels if path.name.startswith(CORE_WHEEL_PREFIX)]
    if len(wheels) != 1 or len(core) != 1:
        raise RuntimeError("Build exactly one Windows ARM64 vLLM wheel first")
    subprocess.run([sys.executable, str(ROOT / "scripts/check_wheels.py"),
                    *map(str, core)], cwd=ROOT, check=True)
    install_entries = [(path, "wheels/" + path.name) for path in core]
    install_entries.append((_VERSION["manifest_path"](), "manifest.json"))
    for name in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "sources.lock.json", "assets/vllm.png", "assets/monitor-screenshot.png"):
        install_entries.append((ROOT / name, name))
    build_info = output / "build-info.json"
    if build_info.is_file():
        install_entries.append((build_info, "build-info.json"))
    for folder in ("configs", "requirements"):
        install_entries.extend((path, path.relative_to(ROOT).as_posix())
                               for path in (ROOT / folder).rglob("*") if path.is_file())
    for name in ("scripts/install.ps1", "scripts/install-desktop.ps1", "scripts/README.md", "tests/README.md"):
        install_entries.append((ROOT / name, name))
    monitor = ROOT / "spark_monitor"
    for required in ("Monitor.ps1", "DesktopBridge.cs", "MonitorTheme.cs", "MonitorLayout.cs", "MonitorShell.cs", "MonitorWindow.cs",
                     "monitor.ico", "backend.py", "weights.json"):
        if not (monitor / required).is_file():
            raise FileNotFoundError("Missing desktop Monitor component: " + required)
    for path in sorted(monitor.iterdir()):
        if path.is_file() and path.suffix in (".py", ".ps1", ".cs", ".ico", ".json"):
            install_entries.append((path, path.relative_to(ROOT).as_posix()))
    for name in BENCHMARK_SOURCE_FILES:
        path = ROOT / "benchmarks" / name
        if not path.is_file():
            raise FileNotFoundError("Missing public benchmark source: " + name)
        install_entries.append((path, "benchmarks/" + name))
    template = (ROOT / "Install.cmd").read_text(encoding="utf-8")
    if any(template.count(token) != 1 for token in ("@PROJECT_VERSION@", "@ARCHIVE_SHA256@")):
        raise ValueError("Install.cmd must contain its release version and archive checksum placeholders")
    template = template.replace("@PROJECT_VERSION@", VERSION)
    with installer.open("x", encoding="utf-8", newline="\r\n") as stream:
        stream.write(template.replace("@ARCHIVE_SHA256@", ""))
    install_entries.append((installer, "Install.cmd"))
    archive_created = False
    try:
        archive(install_archive, install_entries)
        archive_created = True
        with install_archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # The outer launcher pins the complete ZIP, including its in-ZIP installer.
        installer.write_text(template.replace("@ARCHIVE_SHA256@", digest), encoding="utf-8", newline="\r\n")
    except BaseException:
        installer.unlink()
        if archive_created:
            install_archive.unlink()
        raise
    print(json.dumps({"directory": str(output), "artifacts": [
        installer.name, install_archive.name, core[0].name,
    ]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
