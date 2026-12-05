using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

namespace SparkMonitor
{
    public static class MonitorShell
    {
        private const string AppId = "vLLM.RTXSpark.Monitor";
        private const uint RelaunchCommand = 2, RelaunchIcon = 3, RelaunchDisplayName = 4, AppUserModelId = 5;
        private static readonly Guid AppUserModel = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3");
        private static readonly string PowerShell = Path.Combine(Environment.SystemDirectory, @"WindowsPowerShell\v1.0\powershell.exe");

        [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
        private class ShellLink {}

        [ComImport, Guid("000214F9-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IShellLinkW
        {
            void GetPath(); void GetIDList(); void SetIDList(); void GetDescription();
            void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
            void GetWorkingDirectory();
            void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string path);
            void GetArguments();
            void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string args);
            void GetHotkey(); void SetHotkey(); void GetShowCmd(); void SetShowCmd(); void GetIconLocation();
            void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
            void SetRelativePath(); void Resolve();
            void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct PropertyKey
        {
            public Guid FormatId;
            public uint Id;
        }

        [StructLayout(LayoutKind.Explicit, Size = 24)]
        private struct PropVariant
        {
            [FieldOffset(0)] public ushort Type;
            [FieldOffset(8)] public IntPtr String;
        }

        [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IPropertyStore
        {
            void GetCount(); void GetAt(); void GetValue();
            [PreserveSig] int SetValue(ref PropertyKey key, ref PropVariant value);
            void Commit();
        }

        [DllImport("shell32.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
        private static extern int SetCurrentProcessExplicitAppUserModelID(string appId);

        [DllImport("shell32.dll", ExactSpelling = true)]
        private static extern int SHGetPropertyStoreForWindow(IntPtr window, ref Guid iid,
            [MarshalAs(UnmanagedType.Interface)] out IPropertyStore store);

        internal static void SetProcessIdentity()
        {
            SetCurrentProcessExplicitAppUserModelID(AppId);
        }

        private static int SetString(IPropertyStore store, uint id, string text)
        {
            var key = new PropertyKey { FormatId = AppUserModel, Id = id };
            var value = new PropVariant();
            if (text != null) {
                value.Type = (ushort)VarEnum.VT_LPWSTR;
                value.String = Marshal.StringToCoTaskMemUni(text);
            }
            try { return store.SetValue(ref key, ref value); }
            finally { Marshal.FreeCoTaskMem(value.String); }
        }

        internal static string IconPath(string script)
        {
            return Path.Combine(Path.GetDirectoryName(script), "monitor.ico");
        }

        private static string QuotePath(string path)
        {
            // Backslashes immediately before the closing quote must be doubled.
            return "\"" + path + new string('\\', path.Length - path.TrimEnd('\\').Length) + "\"";
        }

        private static string Arguments(string script, string python, string root)
        {
            var arguments = "-NoProfile -STA -ExecutionPolicy Bypass -WindowStyle Hidden -File " + QuotePath(script);
            string defaultPython = Path.Combine(root, @".venv\Scripts\python.exe");
            if (!String.Equals(python, defaultPython, StringComparison.OrdinalIgnoreCase))
                arguments += " -Python " + QuotePath(python);
            string defaultRoot = Path.GetDirectoryName(Path.GetDirectoryName(script));
            if (!String.Equals(root.TrimEnd('\\'), (defaultRoot ?? "").TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                arguments += " -Root " + QuotePath(root);
            return arguments;
        }

        public static void SaveShortcut(string path, string script, string python, string root)
        {
            // The WScript shortcut object converts paths through the ANSI code page.
            IShellLinkW link = (IShellLinkW)new ShellLink();
            try {
                link.SetPath(PowerShell);
                link.SetArguments(Arguments(script, python, root));
                link.SetWorkingDirectory(root);
                link.SetDescription("Manage models and the local vLLM server.");
                link.SetIconLocation(IconPath(script), 0);
                var store = (IPropertyStore)link;
                Marshal.ThrowExceptionForHR(SetString(store, AppUserModelId, AppId));
                store.Commit();
                ((IPersistFile)link).Save(path, true);
            } finally { Marshal.FinalReleaseComObject(link); }
        }

        internal static void SetWindowIdentity(IntPtr window, string script, string python, string root, string title)
        {
            SetWindowProperties(window, QuotePath(PowerShell) + " " + Arguments(script, python, root),
                IconPath(script) + ",0", title, AppId);
        }

        internal static void ClearWindowIdentity(IntPtr window)
        {
            SetWindowProperties(window, null, null, null, null);
        }

        private static void SetWindowProperties(IntPtr window, string command, string icon, string title, string id)
        {
            Guid iid = typeof(IPropertyStore).GUID;
            IPropertyStore store;
            if (SHGetPropertyStoreForWindow(window, ref iid, out store) < 0) return;
            try {
                // The window store limits strings to 255 characters. If the command
                // cannot be stored, Explorer can resolve the shortcut from the app ID.
                if (SetString(store, RelaunchCommand, command) >= 0 || title == null)
                    SetString(store, RelaunchDisplayName, title);
                SetString(store, RelaunchIcon, icon);
                // Explorer reads the relaunch properties when the window's ID is assigned.
                SetString(store, AppUserModelId, id);
            } finally { Marshal.FinalReleaseComObject(store); }
        }
    }
}
