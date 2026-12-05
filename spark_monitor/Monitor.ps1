param(
    [string]$Python,
    [string]$Root = (Split-Path $PSScriptRoot -Parent)
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
try {
    if (-not $Python) { $Python = Join-Path $Root '.venv\Scripts\python.exe' }
    $pythonPath = (Resolve-Path -LiteralPath $Python).Path
    $rootPath = (Resolve-Path -LiteralPath $Root).Path
    $sources = @('DesktopBridge.cs', 'MonitorTheme.cs', 'MonitorLayout.cs', 'MonitorShell.cs', 'MonitorWindow.cs') | ForEach-Object { Join-Path $PSScriptRoot $_ }
    Add-Type -LiteralPath $sources -ReferencedAssemblies System,System.Core,System.Drawing,System.Windows.Forms,System.Web.Extensions
    [SparkMonitor.MonitorWindow]::Run($pythonPath, $rootPath, $PSCommandPath)
} catch {
    [System.Windows.Forms.MessageBox]::Show($_.Exception.GetBaseException().Message,
        'vLLM Monitor', 'OK', 'Error') | Out-Null
    exit 1
}
