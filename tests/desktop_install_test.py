"""Exercise the release bootstrap in Windows PowerShell without a network or GPU."""

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest
import venv
import zipfile


ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which("powershell")


@unittest.skipUnless(os.name == "nt" and POWERSHELL and platform.machine().lower() in {"arm64", "aarch64"},
                     "Requires native Windows ARM64 and Windows PowerShell")
class DesktopInstallerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="spark 설치 & paths ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cmd = self.root / "Install.cmd"
        self.cmd.write_bytes((ROOT / "Install.cmd").read_bytes().replace(b"@PROJECT_VERSION@", b"1.2.3"))
        self.result = self.root / "result"
        self.env = dict(os.environ, RTX_SPARK_INSTALLER=str(self.cmd), SETUP_RESULT=str(self.result))

    def test_extracted_install_cmd_invokes_matching_local_installer(self):
        (self.root / "manifest.json").write_text("{}")
        (self.root / "scripts").mkdir()
        (self.root / "scripts/install-desktop.ps1").write_text(
            "param($Version)\n[IO.File]::WriteAllText($env:SETUP_RESULT, $Version)\n")
        # Exercise the real double-click entry point, including cmd's path quoting.
        run = subprocess.run(["cmd", "/d", "/c", "Install.cmd"], cwd=self.root, env=self.env,
                             input=b"\n", capture_output=True, timeout=20)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(self.result.read_text(), "1.2.3")

    def test_standalone_verifies_release_before_running_it(self):
        archive = self.root / "fixture.zip"
        with zipfile.ZipFile(archive, "w") as payload:
            payload.writestr("scripts/install-desktop.ps1",
                             "param($Version)\n[IO.File]::WriteAllText($env:SETUP_RESULT, $Version)\n")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        # Override only the two HTTP calls; hash verification, extraction,
        # launch and cleanup execute the same PowerShell as Install.cmd.
        harness = self.root / "run.ps1"
        harness.write_text("""
function Invoke-RestMethod($Uri) {
    if ($Uri -notlike '*/tags/v1.2.3') { throw "Unexpected tag $Uri" }
    @{tag_name='v1.2.3'; assets=@(@{name='vllm-for-rtx-spark-1.2.3-win_arm64.zip';digest=$env:DIGEST})}
}
function Invoke-WebRequest([switch]$UseBasicParsing, $Uri, $OutFile) {
    if ($Uri -notlike 'https://github.com/*/v1.2.3/vllm-for-rtx-spark-1.2.3-win_arm64.zip') {
        throw "Unexpected asset $Uri"
    }
    [IO.File]::Copy($env:ARCHIVE, $OutFile)
}
$body = [IO.File]::ReadAllText($env:RTX_SPARK_INSTALLER)
$mark = [char]10 + '# Begin PowerShell'
& ([scriptblock]::Create($body.Substring($body.IndexOf($mark) + $mark.Length)))
""", encoding="ascii")
        for checksum, accepted in ((digest, True), ("f" * 64, False), ("missing", False)):
            with self.subTest(checksum=checksum):
                self.result.unlink(missing_ok=True)
                env = dict(self.env, DIGEST="sha256:" + checksum, ARCHIVE=str(archive))
                run = subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass",
                                      "-File", str(harness)], env=env, capture_output=True, timeout=20)
                self.assertEqual(run.returncode == 0, accepted, run.stdout + run.stderr)
                self.assertEqual(self.result.exists(), accepted)
                if accepted:
                    self.assertEqual(self.result.read_text(), "1.2.3")

    def test_published_install_cmd_accepts_its_sibling_zip_offline(self):
        archive = self.root / "vllm-for-rtx-spark-1.2.3-win_arm64.zip"
        with zipfile.ZipFile(archive, "w") as payload:
            payload.writestr("scripts/install-desktop.ps1",
                             "param($Version)\n[IO.File]::WriteAllText($env:SETUP_RESULT, $Version)\n")
        (self.root / "manifest.json").write_text("{}")
        (self.root / "scripts").mkdir()
        (self.root / "scripts/install-desktop.ps1").write_text("throw 'Stale unpacked release'\n")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest().encode()
        self.cmd.write_bytes(self.cmd.read_bytes().replace(b"@ARCHIVE_SHA256@", digest))
        run = subprocess.run(["cmd", "/d", "/c", "Install.cmd"], cwd=self.root, env=self.env,
                             input=b"\n", capture_output=True, timeout=20)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(self.result.read_text(), "1.2.3")

    def test_failed_upgrade_preserves_previous_shortcut(self):
        setup = self.root / "scripts/install-desktop.ps1"
        setup.parent.mkdir()
        shutil.copyfile(ROOT / "scripts/install-desktop.ps1", setup)
        manifest = {"vllm": {"version": "0.32.0"}, "build": {
            "python_tag": "cp313", "abi_tag": "cp313", "platform_tag": "win_arm64"}}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        links = self.root / "shortcuts"
        links.mkdir()
        link = links / "vLLM Monitor.lnk"
        link.write_bytes(b"previous installed version")
        app = self.root / "programs"
        env = dict(self.env)
        env.pop("PSModulePath", None)
        run = subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(setup),
                              "-Version", "1.2.3", "-InstallDirectory", str(app), "-ShortcutDirectory", str(links),
                              "-NoLaunch"], capture_output=True, env=env, timeout=20)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(b"wheel", run.stderr)
        self.assertFalse((app / "1.2.3/installed").exists())
        self.assertEqual(link.read_bytes(), b"previous installed version")

    def test_same_version_refreshes_monitor_without_replacing_runtime_or_edited_presets(self):
        release = self.root / "release"
        setup = release / "scripts/install-desktop.ps1"
        setup.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/install-desktop.ps1", setup)
        programs = self.root / "programs"
        app = programs / "1.2.3"
        environment = app / ".venv"
        venv.EnvBuilder(with_pip=False).create(environment)
        doctor = environment / "Lib/site-packages/vllm/_rtx_spark/runtime/check.py"
        doctor.parent.mkdir(parents=True)
        doctor.write_text("import sys\nassert sys.argv[1:] == ['doctor', '--json']\n")
        (app / "installed").write_text("1.2.3")
        for base in (release, app):
            (base / "spark_monitor").mkdir()
            (base / "configs/test").mkdir(parents=True)
        (release / "spark_monitor/Monitor.ps1").write_text("updated launcher")
        (app / "spark_monitor/Monitor.ps1").write_text("previous launcher")
        (release / "spark_monitor/MonitorTheme.cs").write_text("new theme")
        shutil.copyfile(ROOT / "spark_monitor/MonitorShell.cs", release / "spark_monitor/MonitorShell.cs")
        shutil.copyfile(ROOT / "spark_monitor/monitor.ico", release / "spark_monitor/monitor.ico")
        (release / "configs/test/default.yaml").write_text("default")
        (app / "configs/test/default.yaml").write_text("local edits")
        (release / "configs/test/new.yaml").write_text("new preset")
        (release / "assets").mkdir()
        (release / "assets/vllm.png").write_bytes(b"header logo fixture")
        links = self.root / "shortcuts"
        env = dict(self.env)
        env["PSModulePath"] = str(Path(POWERSHELL).parent / "Modules")
        for _ in range(2):
            run = subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(setup),
                                  "-Version", "1.2.3", "-InstallDirectory", str(programs), "-ShortcutDirectory", str(links),
                                  "-NoLaunch"], capture_output=True, env=env, timeout=20)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual((app / "spark_monitor/Monitor.ps1").read_text(), "updated launcher")
            self.assertEqual((app / "spark_monitor/MonitorTheme.cs").read_text(), "new theme")
            self.assertEqual((app / "configs/test/default.yaml").read_text(), "local edits")
            self.assertEqual((app / "configs/test/new.yaml").read_text(), "new preset")
            self.assertEqual((app / "assets/vllm.png").read_bytes(), b"header logo fixture")
            self.assertTrue((links / "vLLM Monitor.lnk").is_file())

        # Read the same Unicode shortcut metadata Explorer uses for taskbar grouping.
        probe = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$folder = (New-Object -ComObject Shell.Application).NameSpace($env:LINKS)
$item = $folder.ParseName('vLLM Monitor.lnk')
$link = $item.GetLink
$icon = ''
$index = $link.GetIconLocation([ref]$icon)
@{appId=$item.ExtendedProperty('System.AppUserModel.ID'); icon=$icon; index=$index;
  arguments=$link.Arguments} | ConvertTo-Json -Compress
"""
        run = subprocess.run([POWERSHELL, "-NoProfile", "-Command", probe], env=dict(env, LINKS=str(links)),
                             capture_output=True, encoding="utf-8", timeout=15)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        link = json.loads(run.stdout)
        self.assertEqual(link["appId"], "vLLM.RTXSpark.Monitor")
        self.assertEqual(link["index"], 0)
        self.assertEqual(Path(link["icon"]), app / "spark_monitor/monitor.ico")
        self.assertTrue(Path(link["icon"]).is_file())
        self.assertIn(f'-File "{app / "spark_monitor/Monitor.ps1"}"', link["arguments"])


if __name__ == "__main__":
    unittest.main()
