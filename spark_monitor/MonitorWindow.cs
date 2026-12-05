using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Principal;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace SparkMonitor
{
    public sealed partial class MonitorWindow : Form
    {
        private readonly string python, root, scriptPath;
        private readonly NotifyIcon tray = new NotifyIcon();
        private readonly ToolTip tips = new ToolTip();
        private readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 300 };
        private readonly Dictionary<int, string> pending = new Dictionary<int, string>();
        private readonly List<string> diagnostics = new List<string>();
        private List<IDictionary<string, object>> displayedRows = new List<IDictionary<string, object>>();
        private IDictionary<string, object> displayedDetail;
        private List<IDictionary<string, object>> profiles = new List<IDictionary<string, object>>();
        private DesktopBridge bridge;
        private IDictionary<string, object> snapshot;
        private string selected = "", server = "", active = "", downloadState = "";
        private string selectedKey, detailKey, lastYaml, yamlText;
        private string actionError = "";
        private bool ready, quitting, closing, lostBridge;
        private int awaitingStatus;
        private DateTime nextPoll;

        public static void Run(string python, string root, string scriptPath = null)
        {
            MonitorShell.SetProcessIdentity();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            string sid = WindowsIdentity.GetCurrent().User.Value;
            string name = @"Local\vLLM-RTX-Spark-Monitor-" + sid;
            bool first;
            using (var wake = new EventWaitHandle(false, EventResetMode.AutoReset, name + "-Open"))
            using (var mutex = new Mutex(true, name, out first)) {
                if (!first) { wake.Set(); return; }
                try {
                    using (var window = new MonitorWindow(python, root, scriptPath ?? Path.Combine(root, "spark_monitor", "Monitor.ps1"))) {
                        window.timer.Tick += (s, e) => { if (wake.WaitOne(0)) window.RestoreWindow(); };
                        Application.Run(window);
                    }
                } finally { mutex.ReleaseMutex(); }
            }
        }

        private MonitorWindow(string python, string root, string scriptPath)
        {
            this.python = python;
            this.root = root;
            this.scriptPath = scriptPath;
            Text = "vLLM Monitor";
            Font = MonitorLayoutFont;
            ForeColor = MonitorTheme.Text;
            BackColor = MonitorTheme.Back;
            AutoScaleMode = AutoScaleMode.Dpi;
            StartPosition = FormStartPosition.CenterScreen;
            MinimumSize = new Size(820, 570);
            var screen = Screen.PrimaryScreen.WorkingArea;
            Size = new Size(Math.Min(screen.Width, 1010), Math.Min(screen.Height, 730));
            string iconPath = MonitorShell.IconPath(scriptPath);
            if (File.Exists(iconPath)) Icon = new Icon(iconPath);
            BuildLayout();
            tray.Icon = Icon ?? SystemIcons.Application;
            tray.Text = "vLLM Monitor";
            var menu = MonitorTheme.Menu();
            menu.Items.Add("Open Monitor", null, (s, e) => RestoreWindow());
            menu.Items.Add("Exit Monitor", null, (s, e) => AskExit());
            tray.ContextMenuStrip = menu;
            tray.MouseClick += (s, e) => { if (e.Button == MouseButtons.Left) RestoreWindow(); };
            timer.Tick += (s, e) => {
                if (quitting || lostBridge || DateTime.UtcNow < nextPoll || pending.ContainsValue("status")) return;
                nextPoll = DateTime.UtcNow.AddSeconds(Visible ? 1 : 5);
                Send("status");
            };
            RegisterActions();
            FormClosing += (s, e) => {
                if (!closing && e.CloseReason == CloseReason.UserClosing) { e.Cancel = true; Hide(); }
            };
            SetButtons();
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            MonitorShell.SetWindowIdentity(Handle, scriptPath, python, root, Text);
        }

        protected override void OnHandleDestroyed(EventArgs e)
        {
            MonitorShell.ClearWindowIdentity(Handle);
            base.OnHandleDestroyed(e);
        }

        private void RegisterActions()
        {
            log.VisibleChanged += (s, e) => {
                if (log.Visible) MonitorTheme.ShowLogTail(log, MonitorTheme.HorizontalOffset(log));
            };
            models.SelectionChangeCommitted += (s, e) => {
                FillPresets(Convert.ToString(models.SelectedItem), null);
                SelectPreset();
            };
            presets.SelectionChangeCommitted += (s, e) => SelectPreset();
            location.Click += (s, e) => PickFolder("Choose the drive or folder for downloaded models", "storage");
            import.Click += (s, e) => PickFolder("Choose the folder containing the model weights", "import");
            download.Click += (s, e) => {
                Send(downloadState == "downloading" ? "cancel" : "download");
            };
            start.Click += (s, e) => {
                if (lostBridge) { Connect(); return; }
                if (server == "running") {
                    if (Confirm("Restart server", "Restart the running server with the selected profile?")) Send("restart");
                } else if (ready) Send("start");
                else Send("download", "start", true);
            };
            stop.Click += (s, e) => {
                if (Confirm("Stop server", "Finish active requests and stop this server?")) Send("stop");
            };
            copy.Click += (s, e) => {
                try { Clipboard.SetText(endpoint.Text); }
                catch (System.Runtime.InteropServices.ExternalException ex) { ShowError(ex.Message); }
            };
            requests.SelectedIndexChanged += (s, e) => {
                selectedKey = requests.SelectedItems.Count == 0 ? null : (string)requests.SelectedItems[0].Tag;
                displayedDetail = null;
                bool opening = requestSplit.Panel2Collapsed;
                requestSplit.Panel2Collapsed = selectedKey == null;
                if (selectedKey == null) detail.Clear();
                else {
                    ShowSelectedRequest(opening);
                    ReadDetail();
                }
            };
            search.TextChanged += (s, e) => UpdateRequests(snapshot.Obj("metrics"));
            requestStatus.SelectedIndexChanged += (s, e) => UpdateRequests(snapshot.Obj("metrics"));
            showContent.CheckedChanged += (s, e) => { if (displayedDetail != null) RenderDetail(displayedDetail); };
        }

        private sealed class Choice
        {
            internal string Id, Label;
            public override string ToString() { return Label; }
        }

        private void FillPresets(string model, string id)
        {
            presets.BeginUpdate();
            presets.Items.Clear();
            foreach (var p in profiles.Where(p => p.Str("model") == model)) {
                var choice = new Choice { Id = p.Str("id"), Label = p.Str("label") };
                if (choice.Label.Length == 0) choice.Label = p.Str("name");
                presets.Items.Add(choice);
                if (choice.Id == id) presets.SelectedItem = choice;
            }
            if (presets.SelectedIndex < 0 && presets.Items.Count > 0) presets.SelectedIndex = 0;
            presets.EndUpdate();
        }

        private void SelectPreset()
        {
            var choice = presets.SelectedItem as Choice;
            if (choice == null || choice.Id == selected) return;
            Send("select", "profile", choice.Id);
        }

        private void PickFolder(string title, string operation)
        {
            using (var picker = new FolderBrowserDialog { Description = title,
                ShowNewFolderButton = operation == "storage", SelectedPath = snapshot.Str("storage_dir") }) {
                if (picker.ShowDialog(this) == DialogResult.OK) Send(operation, "path", picker.SelectedPath);
            }
        }

        private void RestoreWindow()
        {
            Show();
            if (WindowState == FormWindowState.Minimized) WindowState = FormWindowState.Normal;
            Activate();
            nextPoll = DateTime.MinValue;
        }

        protected override void OnShown(EventArgs e)
        {
            base.OnShown(e);
            MonitorTheme.DarkTitleBar(this);
            tray.Visible = true;
            Connect();
            timer.Start();
        }

        private void Connect()
        {
            if (bridge != null) bridge.Dispose();
            pending.Clear();
            awaitingStatus = 0; actionError = "";
            lostBridge = false;
            bridge = new DesktopBridge(this, python, root);
            bridge.Reply += OnReply;
            bridge.Diagnostic += text => { AddDiagnostic(text); RefreshLog(); };
            bridge.Closed += code => {
                if (quitting) { closing = true; Close(); }
                else { LoseBridge("Monitor backend exited (" + code + "). See Logs for details."); }
            };
            try { bridge.Start(); Send("status"); }
            catch (Exception error) { LoseBridge(error.Message); }
        }

        private void LoseBridge(string message)
        {
            lostBridge = true; pending.Clear();
            state.Text = "Monitor disconnected"; state.ForeColor = MonitorTheme.Muted;
            ShowError(message); SetButtons();
        }

        private void AddDiagnostic(string message)
        {
            diagnostics.Add(message);
            if (diagnostics.Count > 80) diagnostics.RemoveAt(0);
        }

        private void ShowError(string message)
        {
            actionError = message; ShowNotice(message, true);
            tips.SetToolTip(notice, message);
            AddDiagnostic(message); RefreshLog();
        }

        private int Send(string op, string key = null, object value = null)
        {
            if (lostBridge || bridge == null) return 0;
            try {
                int id = bridge.Send(op, key, value);
                pending[id] = op;
                if (op != "status" && op != "detail") {
                    actionError = ""; ShowNotice("", false); SetButtons();
                }
                return id;
            } catch (IOException error) { LoseBridge(error.Message); }
            catch (ObjectDisposedException error) { LoseBridge(error.Message); }
            return 0;
        }

        private void OnReply(IDictionary<string, object> message)
        {
            int id = Convert.ToInt32(message.Get("id"));
            string op;
            if (!pending.TryGetValue(id, out op)) return;
            pending.Remove(id);
            if (op == "status" && id < awaitingStatus) return;
            if (op == "status") awaitingStatus = 0;
            if (!Equals(message.Get("ok"), true)) {
                if (op == "quit") quitting = false;
                if (op == "detail") detail.Clear();
                else ShowError(message.Str("error"));
            } else if (op == "status") ApplyStatus(message.Obj("result"));
            else if (op == "detail") {
                var row = message.Obj("result");
                if (selectedKey != null && row.Str("key") == selectedKey) RenderDetail(row);
            }
            if (op != "status" && op != "detail" && op != "quit") {
                nextPoll = DateTime.UtcNow.AddSeconds(1);
                awaitingStatus = Send("status");
            }
            SetButtons();
        }

        private bool Mutating()
        {
            return pending.Values.Any(op => op != "status" && op != "detail");
        }

        private void SetButtons()
        {
            bool usable = !quitting && !lostBridge && snapshot != null && awaitingStatus == 0 && !Mutating();
            bool fetching = downloadState == "downloading";
            bool stopped = server == "stopped" || server == "failed";
            bool managed = server == "starting" || server == "running" || server == "stopping";
            models.Enabled = presets.Enabled = usable && !fetching && !managed && server != "external";
            location.Enabled = import.Enabled = usable && !fetching && !managed;
            download.Enabled = usable && (fetching || !ready);
            download.Text = fetching ? "Cancel download" : "Download weights";
            start.Text = lostBridge ? "Reconnect" : server == "running" ? "Restart server" :
                ready ? "Start server" : "Download and start";
            start.Enabled = lostBridge || (usable && !fetching && (stopped || (server == "running" && ready)));
            stop.Enabled = usable && (server == "starting" || server == "running");
            copy.Enabled = !lostBridge && (server == "external" || server == "running") && endpoint.Text.Length > 0;
        }

        private void ApplyStatus(IDictionary<string, object> data)
        {
            if (data == null) return;
            snapshot = data;
            var incoming = data.Array("profiles").OfType<IDictionary<string, object>>().ToList();
            bool catalogChanged = !profiles.Select(x => x.Str("id")).SequenceEqual(incoming.Select(x => x.Str("id")));
            profiles = incoming;
            string id = data.Str("profile");
            var choice = presets.SelectedItem as Choice;
            if (catalogChanged || selected != id || choice == null || choice.Id != id) {
                var profile = profiles.FirstOrDefault(x => x.Str("id") == id);
                if (catalogChanged) {
                    models.Items.Clear();
                    foreach (string model in profiles.Select(x => x.Str("model")).Distinct()) models.Items.Add(model);
                }
                models.SelectedItem = profile.Str("model");
                FillPresets(profile.Str("model"), id);
            }
            selected = id;
            var engine = data.Obj("server");
            server = engine.Str("state"); active = engine.Str("profile");
            state.Text = server == "external" ? "External server (read-only)" : server == "occupied" ? "Port in use" :
                CultureInfo.CurrentCulture.TextInfo.ToTitleCase(server);
            state.ForeColor = server == "running" || server == "external" ? MonitorTheme.Green :
                server == "failed" ? ErrorColor : MonitorTheme.Muted;
            statusDot.ForeColor = state.ForeColor;
            endpoint.Text = engine.Str("api_url");
            if (active.Length > 0) tips.SetToolTip(state, "Running profile: " + active);
            else tips.SetToolTip(state, null);
            var selectedProfile = profiles.FirstOrDefault(x => x.Str("id") == selected);
            tips.SetToolTip(presets, selected);
            ready = Equals(data.Get("model_ready"), true);
            string modelStatus = data.Str("model_summary");
            var library = data.Obj("model");
            long remaining = Convert.ToInt64(library.Get("download_bytes"));
            long reserve = Convert.ToInt64(library.Get("ple_reserve_bytes"));
            summary.Text = remaining > 0 ? string.Format("{0:N2} GiB to download", remaining / 1073741824d) :
                (modelStatus.Length > 0 ? modelStatus : (ready ? "Weights ready" : "Weights required"));
            string cache = reserve > 0 ? string.Format("First-start PLE cache: {0:g} GB in {1}",
                reserve / 1e9, library.Str("ple_path")) : "";
            if (!ready && reserve > 0) summary.Text += "   ·   " + cache;
            if (selectedProfile.Get("context") != null && selectedProfile.Get("slots") != null)
                summary.Text += string.Format("   ·   Context {0}   ·   {1} slots", selectedProfile.Number("context", "N0"),
                    selectedProfile.Str("slots"));
            tips.SetToolTip(summary, summary.Text + Environment.NewLine + cache + Environment.NewLine + data.Str("model_dir"));
            string directory = data.Str("storage_dir");
            storage.Text = "Storage: " + directory;
            if (library.Get("free_bytes") != null)
                storage.Text += string.Format("  ({0:N1} GiB free)", Convert.ToDouble(library.Get("free_bytes")) / 1073741824d);
            tips.SetToolTip(storage, directory);
            var transfer = data.Obj("download");
            downloadState = transfer.Str("state");
            bool fetching = downloadState == "downloading";
            progress.Visible = fetching;
            transferRow.Height = fetching ? 4 : 0;
            object fraction = transfer.Get("progress");
            progress.Style = fraction == null ? ProgressBarStyle.Marquee : ProgressBarStyle.Continuous;
            if (fraction != null) progress.Value = Math.Max(0, Math.Min(100, (int)(Convert.ToDouble(fraction) * 100)));
            string alert = engine.Str("error");
            if (fetching || downloadState == "failed") alert = transfer.Str("message");
            if (actionError.Length > 0) alert = actionError;
            ShowNotice(alert, alert.Length > 0 && !fetching);
            hardware.Text = data.Str("hardware") + (cache.Length > 0 ? Environment.NewLine + cache : "");
            tips.SetToolTip(hardware, hardware.Text);
            var metrics = data.Obj("metrics");
            metricsLine.Text = metrics == null || metrics.Count == 0 ? "" :
                string.Format("KV  {0}     Running  {1}     Waiting  {2}", metrics.Number("kv_usage", "P1"),
                    metrics.Number("running", "0"), metrics.Number("waiting", "0"));
            string serving = active.Length > 0 && active != selected ? "Serving  " + active : "";
            footerStatus.Text = serving.Length > 0 ? serving : server == "running" || server == "external" ?
                "Connected" : server == "starting" ? "Loading model" : state.Text;
            string version = metrics.Str("version");
            polling.Text = version.Length > 0 ? "Auto refresh     ·     v" + version : "Auto refresh";
            UpdateRequests(metrics);
            UpdateConfig(selectedProfile, metrics);
            RefreshLog();
            SetButtons();
        }

        private void UpdateRequests(IDictionary<string, object> metrics)
        {
            string query = search.Text.Trim();
            string filter = (requestStatus.SelectedItem as string ?? "").ToLowerInvariant();
            var rows = metrics.Array("requests").OfType<IDictionary<string, object>>()
                .Where(r => r.Str("id").IndexOf(query, StringComparison.OrdinalIgnoreCase) >= 0 &&
                    (requestStatus.SelectedIndex <= 0 || r.Str("status") == filter ||
                     (filter == "active" && (r.Str("status") == "pending" || r.Str("status") == "decode")))).ToList();
            displayedRows = rows;
            topTabs[0].Text = "Requests" + (metrics.Array("requests").Cast<object>().Any() ?
                "   " + metrics.Array("requests").Cast<object>().Count() : "");
            resultCount.Text = rows.Count == 1 ? "1 request" : rows.Count.ToString("N0") + " requests";
            emptyRequests.Text = query.Length > 0 || requestStatus.SelectedIndex > 0 ? "No matching requests." : "No requests yet.";
            emptyRequests.Visible = rows.Count == 0;
            requests.BeginUpdate();
            try {
                var byKey = requests.Items.Cast<ListViewItem>().ToDictionary(x => (string)x.Tag);
                for (int i = 0; i < rows.Count; i++) {
                    var row = rows[i]; string key = row.Str("key");
                    ListViewItem item;
                    if (!byKey.TryGetValue(key, out item)) {
                        item = new ListViewItem { Tag = key };
                        for (int n = 1; n < requests.Columns.Count; n++) item.SubItems.Add("");
                        requests.Items.Insert(i, item);
                    }
                    string identifier = row.Str("id");
                    string keyText = identifier.StartsWith("chatcmpl-", StringComparison.Ordinal) ?
                        identifier.Substring(9) : identifier;
                    string[] fields = { keyText, CultureInfo.CurrentCulture.TextInfo.ToTitleCase(row.Str("status")),
                        row.Number("input", "N0") + " / " + row.Number("output", "N0"),
                        row.Number("prefill_rate", "N1"), row.Number("decode_rate", "N1"),
                        row.Number("gen_rate", "N1"), row.Number("ttft", "N2") };
                    item.ToolTipText = identifier;
                    for (int n = 0; n < fields.Length; n++)
                        if (item.SubItems[n].Text != fields[n]) item.SubItems[n].Text = fields[n];
                    byKey.Remove(key);
                }
                foreach (var expired in byKey.Values) requests.Items.Remove(expired);
            } finally { requests.EndUpdate(); }
            if (Visible && selectedKey != null) ReadDetail();
        }

        private void ReadDetail()
        {
            int key;
            if (!pending.ContainsValue("detail") && int.TryParse(selectedKey, out key)) {
                if (detailKey != selectedKey) detail.Clear();
                detailKey = selectedKey; Send("detail", "key", key);
            }
        }

        private void RenderDetail(IDictionary<string, object> row)
        {
            displayedDetail = row;
            UpdateDetailView();
        }

        private void ExportRequests()
        {
            using (var dialog = new SaveFileDialog { Filter = "JSON file|*.json", FileName = "vllm-requests.json" }) {
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                var current = displayedDetail == null ? null : new Dictionary<string, object>(displayedDetail);
                if (!showContent.Checked && current != null) { current.Remove("prompt"); current.Remove("response"); }
                var json = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };
                try { File.WriteAllText(dialog.FileName, json.Serialize(new { requests = displayedRows, selected = current })); }
                catch (IOException error) { ShowError(error.Message); }
                catch (UnauthorizedAccessException error) { ShowError(error.Message); }
            }
        }

        private void UpdateConfig(IDictionary<string, object> profile, IDictionary<string, object> metrics)
        {
            string path = profile.Str("yaml");
            if (path.Length == 0) path = selected;
            if (path.Length > 0 && !Path.IsPathRooted(path)) {
                path = Path.Combine(root, path.Replace('/', Path.DirectorySeparatorChar));
                if (!File.Exists(path)) path = Path.Combine(root, "configs", selected);
            }
            if (lastYaml != path) {
                lastYaml = path; yamlText = "";
                try { if (File.Exists(path)) yamlText = File.ReadAllText(path); }
                catch (IOException error) { yamlText = error.Message; }
                catch (UnauthorizedAccessException error) { yamlText = error.Message; }
            }
            var text = new StringBuilder().AppendLine(selected).AppendLine();
            if (!string.IsNullOrEmpty(yamlText)) text.Append(yamlText.TrimEnd()).AppendLine();
            var configRows = metrics.Array("config").OfType<object[]>().ToList();
            if (configRows.Count > 0) {
                text.AppendLine().AppendLine("Running configuration");
                foreach (var row in configRows)
                    if (row.Length == 2) text.Append(row[0]).Append(": ").Append(row[1]).AppendLine();
            }
            SetText(config, text.ToString(), false);
        }

        private void RefreshLog()
        {
            var lines = snapshot.Array("logs").Cast<object>().Select(Convert.ToString);
            var events = snapshot.Obj("metrics").Array("events").OfType<IDictionary<string, object>>()
                .Reverse().Select(e => e.Str("level") + "   " + e.Str("message"));
            SetText(log, string.Join(Environment.NewLine, lines.Concat(events).Concat(diagnostics)), true);
        }

        private static void SetText(TextBox box, string text, bool tail)
        {
            text = text.Replace("\r\n", "\n").Replace("\n", Environment.NewLine);
            if (box.Text == text) return;
            int offset = tail ? MonitorTheme.HorizontalOffset(box) : 0;
            int selection = box.SelectionStart;
            box.Text = text;
            box.Select(Math.Min(selection, box.TextLength), 0);
            if (tail) MonitorTheme.ShowLogTail(box, offset);
        }

        private void AskExit()
        {
            if (quitting) return;
            if (!lostBridge && (server == "running" || server == "starting" || server == "stopping" ||
                    downloadState == "downloading") && !Confirm("Exit Monitor", "Stop the server and any downloads, then exit Monitor?")) return;
            if (lostBridge || bridge == null) { closing = true; Close(); return; }
            quitting = true;
            state.Text = "Closing Monitor...";
            Send("quit");
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && !IsDisposed) {
                timer.Stop(); timer.Dispose();
                tray.Visible = false; tray.ContextMenuStrip.Dispose(); tray.Dispose();
                overflow.Dispose();
                tips.Dispose();
                if (bridge != null) bridge.Dispose();
            }
            base.Dispose(disposing);
        }
    }
}
