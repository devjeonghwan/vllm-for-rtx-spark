using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Windows.Forms;
using System.Web.Script.Serialization;

namespace SparkMonitor
{
    public sealed partial class MonitorWindow
    {
        private static readonly Font MonitorLayoutFont = new Font("Segoe UI", 9f);
        private static readonly Font MonoFont = new Font("Consolas", 9f);
        private static readonly Color ErrorColor = Color.FromArgb(236, 153, 141);
        private static readonly Color Strip = Color.FromArgb(29, 29, 29);
        private static readonly Color Bar = Color.FromArgb(37, 37, 37);

        private readonly TableLayoutPanel page = new TableLayoutPanel { Dock = DockStyle.Fill, Margin = Padding.Empty };
        private readonly Label state = Caption("Opening Monitor…"), endpoint = Caption("");
        private readonly Label summary = Caption(""), storage = Caption(""), hardware = Caption("");
        private readonly Label notice = Caption(""), metricsLine = Caption(""), resultCount = Caption("");
        private readonly Label statusDot = Caption("●"), footerStatus = Caption("Connecting"), polling = Caption("Auto refresh");
        private readonly ComboBox models = MonitorTheme.Picker("Model"), presets = MonitorTheme.Picker("Profile");
        private readonly Button start = MonitorTheme.Button("Start server", true), stop = MonitorTheme.Button("Stop");
        private readonly Button download = MonitorTheme.Button("Download weights"), import = MonitorTheme.Button("Use existing folder…");
        private readonly Button location = MonitorTheme.Button("Change storage…"), copy = MonitorTheme.Button("Copy");
        private readonly ProgressBar progress = new ProgressBar { Dock = DockStyle.Fill, Margin = Padding.Empty };
        private readonly RowStyle alertRow = new RowStyle(SizeType.Absolute, 0), transferRow = new RowStyle(SizeType.Absolute, 0);
        private readonly ListView requests = MonitorTheme.RequestList();
        private readonly TextBox detail = Output("Request details"), config = Output("Profile configuration"), log = Output("Server log");
        private readonly SplitContainer requestSplit = new SplitContainer {
            Dock = DockStyle.Fill, Orientation = Orientation.Horizontal, BackColor = MonitorTheme.Line,
            Size = new Size(800, 350), SplitterDistance = 190, SplitterWidth = 3, Panel1MinSize = 68,
            Panel2MinSize = 139, FixedPanel = FixedPanel.Panel2, Panel2Collapsed = true
        };
        private readonly Label emptyRequests = Caption("No requests yet.");
        private readonly TextBox search = new TextBox { AccessibleName = "Search requests", BorderStyle = BorderStyle.None,
            BackColor = MonitorTheme.Back, ForeColor = MonitorTheme.Text, Dock = DockStyle.Fill, Margin = Padding.Empty };
        private readonly ComboBox requestStatus = MonitorTheme.Picker("Request status");
        private readonly ContextMenuStrip overflow = MonitorTheme.Menu();
        private readonly ToolStripMenuItem showContent = new ToolStripMenuItem("Show request text") { CheckOnClick = true, Checked = true };
        private readonly Panel viewHost = Surface(MonitorTheme.Back), detailHost = Surface(Strip);
        private readonly Panel[] views = new Panel[3];
        private readonly SectionTab[] topTabs = new SectionTab[3], detailTabs = new SectionTab[3];
        private readonly Label detailId = Caption("");
        private readonly Label[] detailValues = new Label[8];
        private TableLayoutPanel detailSummary;
        private int currentView, currentDetail;

        private static Label Caption(string text)
        {
            return new Label { Text = text, Dock = DockStyle.Fill, Margin = Padding.Empty, AutoEllipsis = true,
                TextAlign = ContentAlignment.MiddleLeft, ForeColor = MonitorTheme.Muted, BackColor = Color.Transparent };
        }

        private static Panel Surface(Color color)
        {
            return new Panel { Dock = DockStyle.Fill, BackColor = color, Margin = Padding.Empty };
        }

        private static TextBox Output(string name)
        {
            var box = new TextBox { AccessibleName = name, Multiline = true, ReadOnly = true, WordWrap = false,
                ScrollBars = ScrollBars.Both, Dock = DockStyle.Fill, BorderStyle = BorderStyle.None, Margin = Padding.Empty,
                ForeColor = MonitorTheme.Text, BackColor = Strip, Font = MonoFont };
            MonitorTheme.DarkScrollbars(box);
            return box;
        }

        private static TableLayoutPanel Row(Color color, params ColumnStyle[] columns)
        {
            var row = new TableLayoutPanel { Dock = DockStyle.Fill, BackColor = color, ColumnCount = columns.Length,
                RowCount = 1, Margin = Padding.Empty, Padding = Padding.Empty };
            foreach (var column in columns) row.ColumnStyles.Add(column);
            row.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            return row;
        }

        private static ColumnStyle Fixed(float width) { return new ColumnStyle(SizeType.Absolute, width); }
        private static ColumnStyle Flex(float weight = 100) { return new ColumnStyle(SizeType.Percent, weight); }
        private static ColumnStyle Auto() { return new ColumnStyle(SizeType.AutoSize); }

        private static TableLayoutPanel Stack(Color color, params int[] heights)
        {
            var stack = new TableLayoutPanel { Dock = DockStyle.Fill, Margin = Padding.Empty, BackColor = color,
                ColumnCount = 1, RowCount = heights.Length };
            stack.ColumnStyles.Add(Flex());
            foreach (int h in heights) stack.RowStyles.Add(h < 0 ? new RowStyle(SizeType.Percent, 100) : new RowStyle(SizeType.Absolute, h));
            return stack;
        }

        private static void Insert(TableLayoutPanel panel, Control control, int column, int row)
        {
            panel.Controls.Add(control, column, row);
        }

        private sealed class SectionTab : Button
        {
            internal bool Selected;
            internal SectionTab(string text)
            {
                Text = text; AccessibleName = text; Dock = DockStyle.Fill; Margin = Padding.Empty;
                FlatStyle = FlatStyle.Flat; FlatAppearance.BorderSize = 0; Cursor = Cursors.Hand;
            }
            protected override void OnPaint(PaintEventArgs e)
            {
                bool hover = ClientRectangle.Contains(PointToClient(MousePosition));
                e.Graphics.Clear(hover ? MonitorTheme.Raised : Parent.BackColor);
                TextRenderer.DrawText(e.Graphics, Text, Font, ClientRectangle, Selected ? MonitorTheme.Text : MonitorTheme.Muted,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix);
                if (Selected) using (var ink = new SolidBrush(MonitorTheme.Green))
                    e.Graphics.FillRectangle(ink, 0, Height - 2, Width, 2);
                if (Focused && ShowFocusCues)
                    ControlPaint.DrawFocusRectangle(e.Graphics, Rectangle.Inflate(ClientRectangle, -4, -4), MonitorTheme.Text, Parent.BackColor);
            }
        }

        private void BuildLayout()
        {
            page.ColumnCount = 1; page.ColumnStyles.Add(Flex()); page.RowCount = 9;
            foreach (var style in new[] {
                new RowStyle(SizeType.Absolute, 42), new RowStyle(SizeType.Absolute, 100), alertRow, transferRow,
                new RowStyle(SizeType.Absolute, 1), new RowStyle(SizeType.Absolute, 36),
                new RowStyle(SizeType.Absolute, 1), new RowStyle(SizeType.Percent, 100), new RowStyle(SizeType.Absolute, 26)
            }) page.RowStyles.Add(style);
            Controls.Add(page);
            Insert(page, AppBar(), 0, 0);
            Insert(page, ServerStrip(), 0, 1);
            notice.BackColor = Strip; notice.Padding = new Padding(18, 0, 14, 0);
            Insert(page, notice, 0, 2); Insert(page, progress, 0, 3);
            Insert(page, Surface(MonitorTheme.Line), 0, 4);
            var nav = Row(MonitorTheme.Surface, Fixed(96), Fixed(108), Fixed(62), Flex());
            nav.Padding = new Padding(14, 0, 0, 0);
            string[] names = { "Requests", "Configuration", "Logs" };
            for (int i = 0; i < names.Length; i++) {
                int index = i;
                topTabs[i] = new SectionTab(names[i]);
                topTabs[i].Click += (s, e) => SelectView(index);
                Insert(nav, topTabs[i], i, 0);
            }
            Insert(page, nav, 0, 5); Insert(page, Surface(MonitorTheme.Line), 0, 6);
            Insert(page, viewHost, 0, 7);
            views[0] = Surface(MonitorTheme.Back); views[0].Controls.Add(RequestPage());
            views[1] = Surface(Strip); views[1].Controls.Add(ConfigurationPage());
            views[2] = Surface(Strip); views[2].Padding = new Padding(16, 12, 8, 8); views[2].Controls.Add(log);
            foreach (var view in views) viewHost.Controls.Add(view);
            var footer = Row(Bar, Flex(), Auto());
            footer.Padding = new Padding(16, 0, 16, 0);
            Insert(footer, footerStatus, 0, 0);
            polling.AutoSize = true; Insert(footer, polling, 1, 0);
            Insert(page, footer, 0, 8);
            tips.SetToolTip(footerStatus, "Closing this window keeps Monitor in the system tray.");
            SelectView(0);
        }

        private Control AppBar()
        {
            var bar = Row(Bar, Fixed(29), Auto(), Fixed(21), Auto(), Flex(), Auto(), Fixed(52), Fixed(38));
            bar.Padding = new Padding(16, 0, 11, 0);
            var logo = new PictureBox { SizeMode = PictureBoxSizeMode.Zoom, Dock = DockStyle.Fill,
                Margin = new Padding(0, 10, 7, 10) };
            string logoFile = Path.Combine(root, "assets", "vllm.png");
            if (File.Exists(logoFile)) {
                using (var image = Image.FromFile(logoFile)) logo.Image = new Bitmap(image);
                logo.Disposed += (s, e) => logo.Image.Dispose();
            }
            var title = Caption("vLLM Monitor"); title.AutoSize = true;
            title.Font = new Font(MonitorLayoutFont.FontFamily, 10.5f, FontStyle.Bold); title.ForeColor = MonitorTheme.Text;
            Insert(bar, logo, 0, 0); Insert(bar, title, 1, 0);
            var rule = Surface(MonitorTheme.Line); rule.Margin = new Padding(10, 13, 10, 13); Insert(bar, rule, 2, 0);
            var hardwareName = Caption("RTX Spark"); hardwareName.AutoSize = true; Insert(bar, hardwareName, 3, 0);
            endpoint.AutoSize = true; endpoint.Font = MonoFont; Insert(bar, endpoint, 5, 0);
            copy.AccessibleName = "Copy API address"; tips.SetToolTip(copy, "Copy API address");
            copy.Margin = new Padding(6, 8, 0, 8); Insert(bar, copy, 6, 0);
            var menu = MonitorTheme.Button("•••");
            menu.AccessibleName = "Monitor options"; menu.Margin = new Padding(6, 8, 0, 8);
            overflow.Items.Add(showContent);
            overflow.Items.Add("Export requests as JSON…", null, (s, e) => ExportRequests());
            overflow.Items.Add(new ToolStripSeparator());
            overflow.Items.Add("Exit Monitor", null, (s, e) => AskExit());
            menu.Click += (s, e) => overflow.Show(menu, new Point(menu.Width, menu.Height), ToolStripDropDownDirection.BelowLeft);
            tips.SetToolTip(menu, "Monitor options"); Insert(bar, menu, 7, 0);
            return bar;
        }

        private Control ServerStrip()
        {
            var strip = Stack(Strip, 18, 34, 30);
            strip.Padding = new Padding(16, 9, 16, 6);
            var labels = Row(Strip, Flex(46), Flex(54), Fixed(204));
            Insert(labels, Caption("Model"), 0, 0); Insert(labels, Caption("Profile"), 1, 0);
            Insert(strip, labels, 0, 0);
            var actions = Row(Strip, Flex(46), Flex(54), Fixed(132), Fixed(72));
            models.Margin = presets.Margin = new Padding(0, 2, 12, 0);
            start.Margin = new Padding(0, 1, 6, 4); stop.Margin = new Padding(0, 1, 0, 4);
            Insert(actions, models, 0, 0); Insert(actions, presets, 1, 0);
            Insert(actions, start, 2, 0); Insert(actions, stop, 3, 0); Insert(strip, actions, 0, 1);
            var stats = Row(Strip, Fixed(15), Auto(), Flex(), Auto());
            statusDot.Font = new Font(MonitorLayoutFont.FontFamily, 8f); Insert(stats, statusDot, 0, 0);
            state.AutoSize = true; state.Margin = new Padding(0, 0, 19, 0); Insert(stats, state, 1, 0);
            Insert(stats, summary, 2, 0);
            metricsLine.AutoSize = true; metricsLine.Font = MonoFont; Insert(stats, metricsLine, 3, 0);
            Insert(strip, stats, 0, 2);
            return strip;
        }

        private Control RequestPage()
        {
            var stack = Stack(MonitorTheme.Back, 42, 1, -1);
            var filters = Row(Strip, Fixed(222), Fixed(148), Flex(), Auto());
            filters.Padding = new Padding(16, 7, 16, 5);
            var searchBox = Surface(MonitorTheme.Back); searchBox.Margin = new Padding(0, 0, 9, 2);
            searchBox.Padding = new Padding(27, 4, 5, 3);
            var placeholder = Caption("Search requests");
            placeholder.Cursor = Cursors.IBeam; placeholder.Click += (s, e) => search.Focus();
            searchBox.Paint += (s, e) => {
                using (var pen = new Pen(search.Focused ? MonitorTheme.Green : MonitorTheme.Line)) {
                    e.Graphics.DrawRectangle(pen, 0, 0, searchBox.Width - 1, searchBox.Height - 1);
                    pen.Color = MonitorTheme.Muted;
                    e.Graphics.DrawEllipse(pen, 9, 8, 7, 7); e.Graphics.DrawLine(pen, 15, 14, 19, 18);
                }
            };
            EventHandler updateSearch = (s, e) => { placeholder.Visible = !search.Focused && search.TextLength == 0; searchBox.Invalidate(); };
            search.GotFocus += updateSearch; search.LostFocus += updateSearch; search.TextChanged += updateSearch;
            searchBox.Click += (s, e) => search.Focus();
            searchBox.Controls.Add(search); searchBox.Controls.Add(placeholder); placeholder.BringToFront();
            Insert(filters, searchBox, 0, 0);
            requestStatus.Items.AddRange(new[] { "All statuses", "Active", "Completed", "Cancelled", "Failed" });
            requestStatus.SelectedIndex = 0; requestStatus.Margin = new Padding(0, 0, 0, 2);
            Insert(filters, requestStatus, 1, 0);
            resultCount.AutoSize = true; Insert(filters, resultCount, 3, 0);
            Insert(stack, filters, 0, 0); Insert(stack, Surface(MonitorTheme.Line), 0, 1);
            Insert(stack, requestSplit, 0, 2);
            requestSplit.Panel1.BackColor = MonitorTheme.Back; requestSplit.Panel2.BackColor = Strip;
            requestSplit.Panel1.Controls.Add(requests);
            requests.ShowItemToolTips = true;
            foreach (string column in new[] { "Request", "Status", "Input / Output", "Prefill tok/s", "Decode tok/s", "Gen tok/s", "TTFT (s)" })
                requests.Columns.Add(column);
            requests.Resize += (s, e) => SizeColumns();
            SizeColumns();
            emptyRequests.Dock = DockStyle.None; emptyRequests.AutoSize = true; emptyRequests.BackColor = MonitorTheme.Back;
            emptyRequests.Location = new Point(16, 44); requestSplit.Panel1.Controls.Add(emptyRequests); emptyRequests.BringToFront();
            requestSplit.Panel2.Controls.Add(DetailPanel());
            return stack;
        }

        private void SizeColumns()
        {
            if (requests.Columns.Count != 7) return;
            int width = Math.Max(1, requests.Width - MonitorTheme.VerticalScrollbarWidth(requests) - 2);
            int[] fractions = { 23, 15, 17, 12, 12, 11, 10 };
            int used = 0;
            for (int i = 0; i < fractions.Length; i++) {
                int cell = i == fractions.Length - 1 ? width - used : width * fractions[i] / 100;
                if (requests.Columns[i].Width != cell) requests.Columns[i].Width = cell;
                used += cell;
            }
        }

        private Control ConfigurationPage()
        {
            var pane = Stack(Strip, 25, 35, 52, 1, 30, -1);
            pane.Padding = new Padding(16, 6, 16, 8);
            var files = Caption("Model files"); files.ForeColor = MonitorTheme.Text; Insert(pane, files, 0, 0);
            var actions = Row(Strip, Flex(), Fixed(122), Fixed(145), Fixed(133));
            Insert(actions, storage, 0, 0); Insert(actions, location, 1, 0); Insert(actions, import, 2, 0); Insert(actions, download, 3, 0);
            foreach (Button button in new[] { location, import, download }) button.Margin = new Padding(6, 2, 0, 5);
            Insert(pane, actions, 0, 1); Insert(pane, hardware, 0, 2);
            Insert(pane, Surface(MonitorTheme.Line), 0, 3);
            var label = Caption("YAML configuration"); label.ForeColor = MonitorTheme.Text; Insert(pane, label, 0, 4);
            Insert(pane, config, 0, 5); return pane;
        }

        private Control DetailPanel()
        {
            var pane = Stack(Strip, 34, 1, -1);
            var head = Row(Bar, Flex(), Fixed(78), Fixed(74), Fixed(56), Fixed(35));
            head.Padding = new Padding(16, 0, 7, 0);
            detailId.Font = MonoFont; detailId.ForeColor = MonitorTheme.Text;
            Insert(head, detailId, 0, 0);
            var names = new[] { "Summary", "Content", "JSON" };
            for (int i = 0; i < names.Length; i++) {
                int index = i;
                detailTabs[i] = new SectionTab(names[i]); detailTabs[i].Click += (s, e) => SelectDetail(index);
                Insert(head, detailTabs[i], i + 1, 0);
            }
            var close = MonitorTheme.Button("×"); close.AccessibleName = "Close request details";
            close.Margin = new Padding(5, 4, 0, 4);
            close.Click += (s, e) => { requests.SelectedItems.Clear(); requests.Focus(); };
            Insert(head, close, 4, 0); Insert(pane, head, 0, 0); Insert(pane, Surface(MonitorTheme.Line), 0, 1);
            detailHost.Padding = new Padding(16, 8, 8, 6); Insert(pane, detailHost, 0, 2);
            detailSummary = new TableLayoutPanel { ColumnCount = 4, RowCount = 4, Dock = DockStyle.Fill, MaximumSize = new Size(0, 94),
                BackColor = Strip, Margin = Padding.Empty };
            foreach (var c in new[] { Fixed(92), Fixed(104), Fixed(105), Flex() }) detailSummary.ColumnStyles.Add(c);
            string[] keys = { "Queue", "Received", "Prefill", "TTFT", "Decode", "Finish reason", "Total", "Cached tokens" };
            for (int i = 0; i < keys.Length; i++) {
                if (i % 2 == 0) detailSummary.RowStyles.Add(new RowStyle(SizeType.Percent, 25));
                var value = Caption("—"); value.ForeColor = MonitorTheme.Text; value.Font = MonoFont; detailValues[i] = value;
                Insert(detailSummary, Caption(keys[i]), (i % 2) * 2, i / 2);
                Insert(detailSummary, value, (i % 2) * 2 + 1, i / 2);
            }
            detailHost.Controls.Add(detail); detailHost.Controls.Add(detailSummary); SelectDetail(0);
            return pane;
        }

        private void SelectView(int index)
        {
            currentView = index;
            for (int i = 0; i < views.Length; i++) {
                views[i].Visible = i == index; topTabs[i].Selected = i == index; topTabs[i].Invalidate();
            }
        }

        private void SelectDetail(int index)
        {
            currentDetail = index;
            for (int i = 0; i < detailTabs.Length; i++) {
                detailTabs[i].Selected = i == index; detailTabs[i].Invalidate();
            }
            detailSummary.Visible = index == 0; detail.Visible = index != 0;
            UpdateDetailView();
        }

        private void ShowSelectedRequest(bool opening)
        {
            int desired = Math.Min(165, Math.Max(104, requestSplit.ClientSize.Height / 2));
            if (opening && requestSplit.Height >= desired + requestSplit.Panel1MinSize + requestSplit.SplitterWidth)
                requestSplit.SplitterDistance = requestSplit.Height - desired - requestSplit.SplitterWidth;
            detailId.Text = requests.SelectedItems[0].Text;
            foreach (var label in detailValues) label.Text = "—";
            detail.Clear();
        }

        private void UpdateDetailView()
        {
            var row = displayedDetail;
            if (row == null) return;
            detailId.Text = row.Str("id");
            if (currentDetail == 0) {
                var received = row.Get("created");
                var values = new[] { Seconds(row, "queue"),
                    received == null ? "—" : DateTimeOffset.FromUnixTimeSeconds((long)Convert.ToDouble(received)).LocalDateTime.ToString("T"),
                    Seconds(row, "prefill"), Seconds(row, "ttft"), Seconds(row, "decode"), row.Str("finish_reason"),
                    Seconds(row, "total"), row.Number("cached", "N0") };
                for (int i = 0; i < values.Length; i++) detailValues[i].Text = values[i].Length == 0 ? "—" : values[i];
                return;
            }
            if (currentDetail == 1) {
                string content = showContent.Checked ? "Prompt\n" + row.Str("prompt") + "\n\nResponse\n" + row.Str("response") :
                    "Request text is hidden. Enable Show request text in Monitor options to view it.";
                SetText(detail, content, false);
            } else {
                var fields = new Dictionary<string, object>(row);
                if (!showContent.Checked) { fields.Remove("prompt"); fields.Remove("response"); }
                var json = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };
                string content = "{\n" + string.Join(",\n", fields.Select(pair =>
                    "  " + json.Serialize(pair.Key) + ": " + json.Serialize(pair.Value))) + "\n}";
                SetText(detail, content, false);
            }
        }

        private static string Seconds(IDictionary<string, object> row, string key)
        {
            return row.Get(key) == null ? "—" : row.Number(key, "0.00") + " s";
        }

        private bool Confirm(string action, string question)
        {
            using (var dialog = new Form { Text = action, Font = Font, ForeColor = MonitorTheme.Text,
                BackColor = MonitorTheme.Surface, FormBorderStyle = FormBorderStyle.FixedDialog,
                StartPosition = FormStartPosition.CenterParent, ShowInTaskbar = false, ShowIcon = false,
                MinimizeBox = false, MaximizeBox = false, ClientSize = new Size(410, 119) }) {
                var pane = Stack(MonitorTheme.Surface, -1, 34);
                pane.Padding = new Padding(18, 8, 18, 14); dialog.Controls.Add(pane);
                var message = Caption(question); message.ForeColor = MonitorTheme.Text; Insert(pane, message, 0, 0);
                var actions = Row(MonitorTheme.Surface, Flex(), Fixed(82), Fixed(119));
                var cancel = MonitorTheme.Button("Cancel"); cancel.DialogResult = DialogResult.Cancel;
                var confirm = MonitorTheme.Button(action, true); confirm.Name = "confirmAction";
                confirm.DialogResult = DialogResult.Yes; confirm.Margin = new Padding(7, 2, 0, 2);
                Insert(actions, cancel, 1, 0); Insert(actions, confirm, 2, 0); Insert(pane, actions, 0, 1);
                dialog.AcceptButton = cancel; dialog.CancelButton = cancel; dialog.ActiveControl = cancel;
                dialog.HandleCreated += (s, e) => MonitorTheme.DarkTitleBar(dialog);
                return dialog.ShowDialog(this) == DialogResult.Yes;
            }
        }

        private void ShowNotice(string message, bool error)
        {
            notice.Text = message; tips.SetToolTip(notice, message);
            notice.ForeColor = error ? ErrorColor : MonitorTheme.Text;
            alertRow.Height = string.IsNullOrWhiteSpace(message) ? 0 : 25;
        }

        protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
        {
            if (keyData == (Keys.Control | Keys.F)) { SelectView(0); search.Focus(); return true; }
            if (keyData == (Keys.Control | Keys.Tab)) { SelectView((currentView + 1) % views.Length); return true; }
            if (keyData == Keys.Escape && currentView == 0 && !requestSplit.Panel2Collapsed) {
                requests.SelectedItems.Clear(); requests.Focus(); return true;
            }
            return base.ProcessCmdKey(ref msg, keyData);
        }
    }
}
