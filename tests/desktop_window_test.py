"""Exercise the native Monitor's layout, profile controls and log scrolling."""
import os
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAYOUT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -Path @(Get-ChildItem -LiteralPath spark_monitor -Filter '*.cs' -File | ForEach-Object FullName) -ReferencedAssemblies System,System.Core,System.Drawing,System.Windows.Forms,System.Web.Extensions
if (-not [Windows.Forms.Screen]::PrimaryScreen) { exit 77 }
[Windows.Forms.Application]::SetUnhandledExceptionMode([Windows.Forms.UnhandledExceptionMode]::ThrowException)
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class MonitorScrollProbe {
    [StructLayout(LayoutKind.Sequential)]
    private struct ScrollBarInfo {
        public int size, left, top, right, bottom, buttonSize, thumbTop, thumbBottom, reserved;
        [MarshalAs(UnmanagedType.ByValArray, SizeConst = 6)] public uint[] states;
    }
    [DllImport("user32.dll")] private static extern bool GetScrollBarInfo(
        IntPtr handle, int objectId, ref ScrollBarInfo info);
    [DllImport("user32.dll")] public static extern int GetScrollPos(IntPtr handle, int bar);

    public static bool VerticalBarVisible(IntPtr handle) {
        var info = new ScrollBarInfo { size = Marshal.SizeOf(typeof(ScrollBarInfo)), states = new uint[6] };
        return GetScrollBarInfo(handle, -5, ref info) && (info.states[0] & 0x18000) == 0
            && info.right > info.left && info.bottom > info.top;
    }
}

public static class TaskbarProbe {
    [StructLayout(LayoutKind.Sequential)] private struct Key { public Guid group; public uint id; }
    [StructLayout(LayoutKind.Explicit, Size = 24)] private struct Value {
        [FieldOffset(0)] public ushort type;
        [FieldOffset(8)] public IntPtr text;
    }
    [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPropertyStore {
        void GetCount(); void GetAt(); void GetValue(ref Key key, out Value value);
    }
    [DllImport("shell32.dll", ExactSpelling = true, PreserveSig = false)]
    private static extern void SHGetPropertyStoreForWindow(IntPtr handle, ref Guid iid, out IPropertyStore store);
    [DllImport("ole32.dll")] private static extern int PropVariantClear(ref Value value);

    public static string Read(IntPtr handle, uint id) {
        var key = new Key { group = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), id = id };
        Guid iid = typeof(IPropertyStore).GUID;
        IPropertyStore store;
        SHGetPropertyStoreForWindow(handle, ref iid, out store);
        try {
            Value value;
            store.GetValue(ref key, out value);
            try {
                if (value.type == (ushort)VarEnum.VT_EMPTY) return null;
                if (value.type != (ushort)VarEnum.VT_LPWSTR) throw new InvalidOperationException("Expected string");
                return Marshal.PtrToStringUni(value.text);
            } finally { PropVariantClear(ref value); }
        } finally { Marshal.ReleaseComObject(store); }
    }
}
"@
$flags = [Reflection.BindingFlags]'Instance,NonPublic'
$scriptPath = Join-Path $PWD.Path 'spark_monitor\Monitor.ps1'
$pythonPath = Join-Path $PWD.Path '.venv\Scripts\python.exe'
$form = [SparkMonitor.MonitorWindow].GetConstructors($flags)[0].Invoke([string[]]@($pythonPath, $PWD.Path, $scriptPath))
try {
    $form.ShowInTaskbar = $false
    $null = $form.Handle
    $type = $form.GetType()
    $destroyed = [Collections.Generic.List[string]]::new()
    $form.add_HandleDestroyed({
        try { $destroyed.Add(((2..5 | ForEach-Object { [TaskbarProbe]::Read($oldHandle, $_) }) -join '')) }
        catch { $destroyed.Add($_.Exception.Message) }
    })
    foreach ($creation in 1,2) {
        if ($creation -eq 2) { $type.GetMethod('RecreateHandle', $flags).Invoke($form, @()) }
        $oldHandle = $form.Handle
        if ([TaskbarProbe]::Read($oldHandle, 5) -cne 'vLLM.RTXSpark.Monitor' -or
            [TaskbarProbe]::Read($oldHandle, 4) -cne 'vLLM Monitor' -or
            [TaskbarProbe]::Read($oldHandle, 3) -ne "$(Split-Path $scriptPath)\monitor.ico,0") {
            throw 'Shell could not resolve the Monitor taskbar identity, display name or icon'
        }
        $command = [TaskbarProbe]::Read($oldHandle, 2)
        if (-not $command.Contains('-File "' + $scriptPath + '"')) { throw 'Incorrect taskbar relaunch command' }
    }
    if ($destroyed.Count -ne 1 -or $destroyed[0]) { throw "Could not release the HWND properties: $destroyed" }
    # Win32's window property store accepts strings through 255 UTF-16 units.
    foreach ($customRoot in 'C:\models', ('C:\' + 'x' * 230)) {
        $customScript = 'C:\spark\Monitor.ps1'
        $customPython = 'C:\python\python.exe'
        $ctor = $type.GetConstructors($flags)[0]
        $custom = $ctor.Invoke([string[]]@($customPython, $customRoot, $customScript))
        try {
            $custom.ShowInTaskbar = $false
            $handle = $custom.Handle
            $command = [TaskbarProbe]::Read($handle, 2)
            if ([TaskbarProbe]::Read($handle, 5) -cne 'vLLM.RTXSpark.Monitor' -or
                [TaskbarProbe]::Read($handle, 3) -ne 'C:\spark\monitor.ico,0') { throw 'Incorrect custom taskbar identity' }
            if ($customRoot.Length -gt 200) {
                if ($command -or [TaskbarProbe]::Read($handle, 4)) { throw 'Incomplete relaunch properties on long paths' }
            } elseif (-not $command.Contains('-Python "' + $customPython + '"') -or
                      -not $command.Contains('-Root "' + $customRoot + '"')) { throw 'Lost custom relaunch arguments' }
        } finally { $custom.Dispose() }
    }
    foreach ($name in 'requests','config','log','detail','search') {
        $control = $type.GetField($name, $flags).GetValue($form)
        if ($control.BackColor.GetBrightness() -gt 0.30) {
            throw "Unexpected light native surface: $name"
        }
    }
    foreach ($size in @([Drawing.Size]::new(820,570),[Drawing.Size]::new(1010,730))) {
        $form.Size = $size
        foreach ($view in 0,1,2) {
            $type.GetMethod('SelectView', $flags).Invoke($form, @([int]$view))
            $form.PerformLayout()
            $names = @('start','stop','models','presets')
            if ($view -eq 0) { $names += @('requests','search','requestStatus') }
            if ($view -eq 1) { $names += @('location','import','download','config') }
            if ($view -eq 2) { $names += 'log' }
            foreach ($name in $names) {
                $control = $type.GetField($name, $flags).GetValue($form)
                $parent = $control.Parent
                if ($control.Height -lt 16 -or $control.Width -lt 16 -or $control.Top -lt 0 -or
                    $control.Left -lt 0 -or $control.Right -gt $parent.ClientSize.Width -or
                    $control.Bottom -gt $parent.ClientSize.Height) {
                    throw "Clipped control at window $size on view ${view}: $name ($($control.Bounds); parent $($parent.ClientSize))"
                }
            }
        }
    }
    # Mount the controls without opening the tray icon or starting the Monitor backend.
    $hostForm = [Windows.Forms.Form]::new()
    try {
        $hostForm.Size = $form.Size
        $hostForm.ShowInTaskbar = $false
        $hostForm.Opacity = 0
        $hostForm.Controls.Add($form.Controls[0])
        $hostForm.Show()
        $selectView = $type.GetMethod('SelectView', $flags)
        $apply = $type.GetMethod('ApplyStatus', $flags)
        $json = [Web.Script.Serialization.JavaScriptSerializer]::new()
        $status = $json.DeserializeObject('{"server":{},"logs":[],"storage_dir":"C:\\models"}')
        $models = $type.GetField('models', $flags).GetValue($form)
        $profiles = $type.GetField('presets', $flags).GetValue($form)
        foreach ($server in 'stopped','starting','running','stopping','failed','external','occupied','stopped') {
            $status['server']['state'] = $server
            $apply.Invoke($form, @(,$status))
            $enabled = $server -in 'stopped','failed','occupied'
            if ($models.Enabled -ne $enabled -or $profiles.Enabled -ne $enabled) {
                throw "Incorrect picker availability while server is $server"
            }
        }
        if ($profiles.AccessibleName -ne 'Profile') { throw 'Missing Profile picker' }
        $selectView.Invoke($form, @([int]0))
        $requests = $type.GetField('requests', $flags).GetValue($form)
        $requestRows = @(1..120 | ForEach-Object {
            '{"key":' + $_ + ',"id":"request-' + $_ + '","status":"completed"}'
        })
        $initialColumns = $null
        foreach ($count in 0,1,120,0) {
            $rows = ($requestRows | Select-Object -First $count) -join ','
            $status['metrics'] = $json.DeserializeObject('{"requests":[' + $rows + ']}')
            $apply.Invoke($form, @(,$status))
            [Windows.Forms.Application]::DoEvents()
            if ($requests.Items.Count -ne $count -or -not [MonitorScrollProbe]::VerticalBarVisible($requests.Handle)) {
                throw "Request list must display its vertical scrollbar with $count rows"
            }
            $columns = ($requests.Columns | ForEach-Object Width) -join ','
            if ($null -eq $initialColumns) {
                $initialColumns = $columns
                $initialWidth = $requests.ClientSize.Width
            } elseif ($columns -ne $initialColumns -or $requests.ClientSize.Width -ne $initialWidth) {
                throw "Request list width or columns changed with $count rows"
            }
        }
        $log = $type.GetField('log', $flags).GetValue($form)
        $longLine = 'Long log line ' * 30
        $status['logs'] = @($longLine) + @(1..150 | ForEach-Object { "Line $_" }) + @($longLine)
        $apply.Invoke($form, @(,$status))
        $selectView.Invoke($form, @([int]2))
        function Assert-LogTail {
            $bottom = [Drawing.Point]::new(1, $log.ClientSize.Height - 1)
            if ($log.GetLineFromCharIndex($log.GetCharIndexFromPosition($bottom)) -ne $log.Lines.Length - 1) {
                throw 'Latest log line is outside the viewport'
            }
        }
        Assert-LogTail
        if ([MonitorScrollProbe]::GetScrollPos($log.Handle, 0) -ne 0) { throw 'Opening Logs scrolled horizontally' }
        $status['logs'] += "Line 151: $longLine"
        $apply.Invoke($form, @(,$status))
        Assert-LogTail
        if ([MonitorScrollProbe]::GetScrollPos($log.Handle, 0) -ne 0) { throw 'New log scrolled horizontally' }
        $log.Select($longLine.Length - 1, 0)
        $log.ScrollToCaret()
        $scrollX = [MonitorScrollProbe]::GetScrollPos($log.Handle, 0)
        $scrollY = [MonitorScrollProbe]::GetScrollPos($log.Handle, 1)
        if ($scrollX -le 0) { throw 'Failed to scroll the long first log line horizontally' }
        $apply.Invoke($form, @(,$status))
        if ($log.SelectionStart -ne $longLine.Length - 1 -or
            [MonitorScrollProbe]::GetScrollPos($log.Handle, 0) -ne $scrollX -or
            [MonitorScrollProbe]::GetScrollPos($log.Handle, 1) -ne $scrollY) {
            throw 'An unchanged log moved the selection or scrollbar'
        }
        $status['logs'] += 'Line 152'
        $apply.Invoke($form, @(,$status))
        Assert-LogTail
        if ([MonitorScrollProbe]::GetScrollPos($log.Handle, 0) -ne $scrollX) {
            throw 'New log did not preserve the horizontal scroll position'
        }
    } finally { $hostForm.Dispose() }
} finally { $form.Dispose() }
"""


@unittest.skipUnless(os.name == "nt", "Requires native Windows Forms")
class DesktopWindowTests(unittest.TestCase):
    def test_layout_profile_controls_and_log_scrolling(self):
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-STA", "-Command", LAYOUT],
                                cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=30,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode == 77:
            self.skipTest("No Windows desktop available")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
