@echo off
setlocal DisableDelayedExpansion
set "RTX_SPARK_INSTALLER=%~f0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "try { $body = [IO.File]::ReadAllText($env:RTX_SPARK_INSTALLER); $mark = [char]10 + '# Begin PowerShell'; & ([scriptblock]::Create($body.Substring($body.IndexOf($mark) + $mark.Length))) } catch { Write-Host $_.Exception.Message -ForegroundColor Red; exit 1 }"
if not errorlevel 1 exit /b 0
echo.
pause
exit /b 1
# Begin PowerShell
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PSModulePath = "$PSHOME\Modules;" + $env:PSModulePath
if ([Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'Arm64') {
    throw 'vLLM for RTX Spark requires Windows on ARM64.'
}
$version = '@PROJECT_VERSION@'
$expected = '@ARCHIVE_SHA256@'
$root = Split-Path -LiteralPath $env:RTX_SPARK_INSTALLER
$api = 'https://api.github.com/repos/devjeonghwan/vllm-for-rtx-spark/releases'
$releases = 'https://github.com/devjeonghwan/vllm-for-rtx-spark/releases/download'
if ($version.StartsWith('@')) {
    # An unstamped source checkout uses the published release.
    $release = Invoke-RestMethod -Uri "$api/latest"
    $version = $release.tag_name -replace '^v', ''
}
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw 'Invalid release version.' }
$setup = 'scripts\install-desktop.ps1'
if ($expected -notmatch '^[0-9a-f]{64}$' -and
    (Test-Path -LiteralPath (Join-Path $root 'manifest.json') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $root $setup) -PathType Leaf)) {
    & (Join-Path $root $setup) -Version $version
    return
}

$assetName = "vllm-for-rtx-spark-$version-win_arm64.zip"
if ($expected -notmatch '^[0-9a-f]{64}$') {
    if (-not $release) { $release = Invoke-RestMethod -Uri "$api/tags/v$version" }
    $asset = @($release.assets | Where-Object name -eq $assetName)
    if ($release.tag_name -ne "v$version" -or $asset.Count -ne 1 -or
        $asset[0].digest -notmatch '^sha256:([0-9a-f]{64})$') {
        throw "A verified ARM64 installation ZIP is unavailable for v$version."
    }
    $expected = $Matches[1]
}
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$work = Join-Path $tempRoot ("rtx-spark-setup-" + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($work) | Out-Null
try {
    $zip = Join-Path $root $assetName
    if (-not (Test-Path -LiteralPath $zip -PathType Leaf)) {
        Write-Host "Downloading vLLM for RTX Spark $version..."
        $zip = Join-Path $work $assetName
        Invoke-WebRequest -UseBasicParsing -Uri "$releases/v$version/$assetName" -OutFile $zip
    }
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) {
        throw 'Installation ZIP checksum mismatch. Run the installer again to retry.'
    }
    $unpacked = Join-Path $work 'release'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($zip, $unpacked)
    $installer = Join-Path $unpacked $setup
    if (-not (Test-Path -LiteralPath $installer -PathType Leaf)) {
        throw "Release v$version does not include the desktop Monitor installer."
    }
    & $installer -Version $version
} finally {
    if ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($work)) -eq $tempRoot.TrimEnd('\')) {
        Remove-Item -LiteralPath $work -Recurse -Force
    }
}
