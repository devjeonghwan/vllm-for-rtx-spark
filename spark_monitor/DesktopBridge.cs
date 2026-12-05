using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace SparkMonitor
{
    // Windows PowerShell loads these sources using the inbox .NET Framework compiler.
    internal static class JsonField
    {
        internal static object Get(this IDictionary<string, object> data, string key)
        {
            object value;
            return data != null && data.TryGetValue(key, out value) ? value : null;
        }

        internal static string Str(this IDictionary<string, object> data, string key)
        {
            return Convert.ToString(data.Get(key), CultureInfo.InvariantCulture);
        }

        internal static IDictionary<string, object> Obj(this IDictionary<string, object> data, string key)
        {
            return data.Get(key) as IDictionary<string, object>;
        }

        internal static IEnumerable Array(this IDictionary<string, object> data, string key)
        {
            return data.Get(key) as IList ?? new object[0];
        }

        internal static string Number(this IDictionary<string, object> data, string key, string format)
        {
            object number = data.Get(key);
            return number == null ? "-" : Convert.ToDouble(number, CultureInfo.InvariantCulture).ToString(format);
        }
    }

    internal sealed class DesktopBridge : IDisposable
    {
        private readonly Control owner;
        private readonly Process process;
        private readonly JavaScriptSerializer json = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };
        private StreamWriter input;
        private int nextId;
        private bool disposed;
        internal event Action<IDictionary<string, object>> Reply;
        internal event Action<string> Diagnostic;
        internal event Action<int> Closed;

        internal DesktopBridge(Control owner, string python, string root)
        {
            this.owner = owner;
            var start = new ProcessStartInfo(python, "-u -m spark_monitor.backend") {
                WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
            };
            start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            process = new Process { StartInfo = start, EnableRaisingEvents = true };
            process.OutputDataReceived += (s, e) => {
                if (e.Data != null) Dispatch(delegate { Parse(e.Data); });
            };
            process.ErrorDataReceived += (s, e) => {
                if (e.Data != null) Dispatch(delegate { Diagnostic(e.Data); });
            };
            process.Exited += (s, e) => Dispatch(delegate { Closed(process.ExitCode); });
        }

        internal void Start()
        {
            process.Start();
            input = new StreamWriter(process.StandardInput.BaseStream, new UTF8Encoding(false)) {
                AutoFlush = true, NewLine = "\n"
            };
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
        }

        private void Dispatch(Action action)
        {
            try {
                owner.BeginInvoke((MethodInvoker)delegate { if (!disposed) action(); });
            } catch (InvalidOperationException) {
                // Windows can end the UI session while a pipe read is in flight.
            }
        }

        private void Parse(string line)
        {
            IDictionary<string, object> message;
            try {
                message = json.DeserializeObject(line) as IDictionary<string, object>;
            } catch (ArgumentException e) {
                Diagnostic("Invalid Monitor reply: " + e.Message);
                return;
            }
            if (message != null && message.Get("id") != null) Reply(message);
        }

        internal int Send(string op, string key, object value)
        {
            var request = new Dictionary<string, object> { { "id", ++nextId }, { "op", op } };
            if (key != null) request[key] = value;
            input.WriteLine(json.Serialize(request));
            return nextId;
        }

        public void Dispose()
        {
            disposed = true;
            if (input != null) {
                try { input.Close(); } catch (IOException) { }
            }
            process.Dispose();
        }
    }
}
