param(
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version,
    [string]$InstallDirectory = (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Programs\vLLM for RTX Spark'),
    [string]$ShortcutDirectory = [Environment]::GetFolderPath('Programs'),
    [switch]$NoLaunch
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$release = Split-Path $PSScriptRoot -Parent
$appBase = [IO.Path]::GetFullPath($InstallDirectory)
$app = Join-Path $appBase $Version
$environment = Join-Path $app '.venv'
$python = Join-Path $environment 'Scripts\python.exe'
$monitor = Join-Path $app 'spark_monitor\Monitor.ps1'
$ready = Join-Path $app 'installed'

function Install-PrivateUv {
    $tools = Join-Path $appBase 'tools\uv-0.13.13'
    $uv = Join-Path $tools 'uv.exe'
    $exeHash = '61f65be01fdd01dbb2db6dd084f3a075da4743fab7a7b4b47b9ff1eae121a424'
    if ((Test-Path -LiteralPath $uv -PathType Leaf) -and
        (Get-FileHash -LiteralPath $uv -Algorithm SHA256).Hash -eq $exeHash) { return $uv }

    Write-Host 'Preparing the ARM64 package installer...'
    [IO.Directory]::CreateDirectory($tools) | Out-Null
    $zip = Join-Path $tools 'uv-aarch64-pc-windows-msvc.zip'
    Invoke-WebRequest -UseBasicParsing -OutFile $zip -Uri (
        'https://github.com/astral-sh/uv/releases/download/0.13.13/uv-aarch64-pc-windows-msvc.zip')
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne
        'c01879cbb34ff21add63abe9a3ff44ce164eebf630b559b9a0fc3776604a86b9') {
        throw 'The downloaded uv archive failed its checksum check. Run Install.cmd again.'
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('uv.exe'), $uv, $true)
    } finally { $archive.Dispose() }
    if ((Get-FileHash -LiteralPath $uv -Algorithm SHA256).Hash -ne $exeHash) {
        throw 'The ARM64 uv executable failed its checksum check.'
    }
    Remove-Item -LiteralPath $zip
    return $uv
}

function Install-Runtime {
    $manifest = Get-Content -LiteralPath (Join-Path $release 'manifest.json') -Raw | ConvertFrom-Json
    $wheel = 'vllm-{0}+rtx_spark.{1}-{2}-{3}-{4}.whl' -f $manifest.vllm.version, $Version,
        $manifest.build.python_tag, $manifest.build.abi_tag, $manifest.build.platform_tag
    if (-not (Test-Path -LiteralPath (Join-Path $release "wheels\$wheel") -PathType Leaf)) {
        throw "The installation ZIP is missing the v$Version wheel."
    }
    $pythonVersion = '3.13.18'
    if (-not $pythonVersion.StartsWith($manifest.platform.python + '.')) {
        throw 'The managed Python version does not match the wheel ABI.'
    }
    $uv = Install-PrivateUv
    $env:PATH = (Split-Path $uv -Parent) + ';' + $env:PATH
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $appBase 'python'
    $request = "cpython-$pythonVersion-windows-aarch64-none"
    Write-Host "Preparing private Python $pythonVersion..."
    & $uv python install --no-bin --no-registry --no-config $request
    if ($LASTEXITCODE) { throw 'Could not prepare the private ARM64 Python runtime.' }
    $basePython = & $uv python find --managed-python --system --no-project --no-config --no-python-downloads $request
    if ($LASTEXITCODE -or -not $basePython) { throw 'Could not find the managed ARM64 Python executable.' }
    if ((Test-Path -LiteralPath $environment -PathType Container) -and
        -not (Test-Path -LiteralPath $python -PathType Leaf)) {
        # Keep an interrupted environment and create the replacement at its final path.
        Rename-Item -LiteralPath $environment -NewName ('.venv-incomplete-' + [guid]::NewGuid().ToString('N'))
    }
    Write-Host 'Installing vLLM and NVIDIA runtime packages...'
    & (Join-Path $PSScriptRoot 'install.ps1') -UseUv -Python $basePython -Environment $environment
}

function Test-InstalledRuntime {
    if (-not ([IO.File]::Exists($ready) -and [IO.File]::Exists($python))) { return $false }
    try {
        # Windows PowerShell represents redirected native stderr as ErrorRecords.
        $ErrorActionPreference = 'Continue'
        & $python -m vllm._rtx_spark.runtime.check doctor --json *> $null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function Install-DesktopFiles {
    foreach ($entry in 'configs', 'spark_monitor', 'assets\vllm.png') {
        $files = Get-ChildItem -LiteralPath (Join-Path $release $entry) -File -Recurse
        foreach ($file in $files) {
            $target = Join-Path $app $file.FullName.Substring($release.Length + 1)
            if ([IO.File]::Exists($target)) {
                if ($entry -eq 'configs') { continue }
                if ((Get-FileHash -LiteralPath $target).Hash -eq (Get-FileHash -LiteralPath $file.FullName).Hash) {
                    continue
                }
            }
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
            $staged = "$target.$([guid]::NewGuid().ToString('N')).tmp"
            try {
                [IO.File]::Copy($file.FullName, $staged)
                if ([IO.File]::Exists($target)) {
                    [IO.File]::Replace($staged, $target, [NullString]::Value)
                } else {
                    [IO.File]::Move($staged, $target)
                }
            } finally { [IO.File]::Delete($staged) }
        }
    }
}

if ([Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'Arm64') {
    throw 'vLLM for RTX Spark requires Windows on ARM64.'
}
[IO.Directory]::CreateDirectory($app) | Out-Null
try {
    $lock = [IO.File]::Open((Join-Path $appBase 'setup.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
} catch [IO.IOException] { throw 'Another installation is in progress. Try again after it finishes.' }
try {
    if (-not (Test-InstalledRuntime)) {
        Install-Runtime
    }
    Install-DesktopFiles
    [IO.File]::WriteAllText($ready, $Version)
    [IO.Directory]::CreateDirectory($ShortcutDirectory) | Out-Null
    $linkPath = Join-Path $ShortcutDirectory 'vLLM Monitor.lnk'
    Add-Type -LiteralPath (Join-Path $app 'spark_monitor\MonitorShell.cs')
    [SparkMonitor.MonitorShell]::SaveShortcut($linkPath, $monitor, $python, $app)
    if (-not $NoLaunch) {
        Write-Host 'Opening vLLM Monitor. You can reopen it from the Start menu.'
        Start-Process -FilePath $linkPath -WindowStyle Hidden
    }
} finally {
    $lock.Dispose()
}
