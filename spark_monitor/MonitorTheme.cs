using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Runtime.InteropServices;
using System.Windows.Forms;

namespace SparkMonitor
{
    internal static class MonitorTheme
    {
        internal static readonly Color Back = Color.FromArgb(25, 25, 25);
        internal static readonly Color Surface = Color.FromArgb(32, 32, 32);
        internal static readonly Color Raised = Color.FromArgb(41, 41, 41);
        internal static readonly Color Line = Color.FromArgb(58, 58, 58);
        internal static readonly Color Muted = Color.FromArgb(164, 164, 164);
        internal static readonly Color Text = Color.FromArgb(224, 224, 224);
        internal static readonly Color Green = Color.FromArgb(118, 185, 0);
        private static readonly Color Hover = Color.FromArgb(53, 53, 53);
        private static readonly Color Disabled = Color.FromArgb(130, 130, 130);
        private static readonly Color Edge = Color.FromArgb(71, 71, 71);
        private static readonly Color Header = Color.FromArgb(37, 37, 37);
        private static readonly Color RowRule = Color.FromArgb(43, 43, 43);
        private static readonly Color Selection = Color.FromArgb(42, 48, 35);
        private const TextFormatFlags LabelFlags = TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine |
            TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding | TextFormatFlags.EndEllipsis;

        [DllImport("dwmapi.dll")]
        private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attribute, ref int value, int size);
        [DllImport("uxtheme.dll", CharSet = CharSet.Unicode)]
        private static extern int SetWindowTheme(IntPtr hwnd, string subAppName, string subIdList);
        [DllImport("user32.dll")]
        private static extern IntPtr SendMessage(IntPtr hwnd, int message, IntPtr wParam, IntPtr lParam);
        [DllImport("user32.dll")]
        private static extern int GetScrollPos(IntPtr hwnd, int bar);
        [DllImport("user32.dll")]
        private static extern int GetSystemMetricsForDpi(int index, uint dpi);
        [DllImport("user32.dll")]
        private static extern uint GetDpiForWindow(IntPtr hwnd);

        internal static int VerticalScrollbarWidth(Control control)
        {
            return control.IsHandleCreated ? GetSystemMetricsForDpi(2, GetDpiForWindow(control.Handle)) :
                                            SystemInformation.VerticalScrollBarWidth;
        }

        internal static int HorizontalOffset(TextBox box)
        {
            return box.IsHandleCreated ? GetScrollPos(box.Handle, 0) : 0; // SB_HORZ
        }

        internal static void ShowLogTail(TextBox box, int horizontalOffset)
        {
            if (!box.IsHandleCreated) return;
            // Scroll the multiline edit vertically without bringing the end of a long line into view.
            SendMessage(box.Handle, 0x115, new IntPtr(7), IntPtr.Zero); // WM_VSCROLL / SB_BOTTOM
            if (HorizontalOffset(box) != horizontalOffset)
                SendMessage(box.Handle, 0x114, new IntPtr((horizontalOffset << 16) | 4), IntPtr.Zero); // SB_THUMBPOSITION
        }

        internal static void DarkTitleBar(Form window)
        {
            int enabled = 1;
            DwmSetWindowAttribute(window.Handle, 20, ref enabled, sizeof(int));
            int caption = ColorTranslator.ToWin32(Surface);
            DwmSetWindowAttribute(window.Handle, 35, ref caption, sizeof(int));
        }

        internal static void DarkScrollbars(Control control)
        {
            if (control.IsHandleCreated) SetWindowTheme(control.Handle, "DarkMode_Explorer", null);
            control.HandleCreated += (s, e) => SetWindowTheme(control.Handle, "DarkMode_Explorer", null);
        }

        internal static Button Button(string text, bool primary = false)
        {
            return new MonitorButton(primary) {
                Text = text, AutoSize = true, Dock = DockStyle.Fill,
                Padding = new Padding(8, 0, 8, 0), Margin = new Padding(4, 2, 0, 2)
            };
        }

        internal static ComboBox Picker(string accessibleName)
        {
            return new MonitorPicker {
                AccessibleName = accessibleName, Dock = DockStyle.Fill,
                IntegralHeight = false, DropDownHeight = 300
            };
        }

        internal static ListView RequestList()
        {
            return new RequestListView {
                Dock = DockStyle.Fill, View = View.Details, FullRowSelect = true,
                MultiSelect = false, HideSelection = false, AccessibleName = "Requests"
            };
        }

        internal static ContextMenuStrip Menu()
        {
            return new ContextMenuStrip {
                BackColor = Raised, ForeColor = Text,
                Renderer = new ToolStripProfessionalRenderer(new MenuColors()) { RoundedEdges = false }
            };
        }

        private class MenuColors : ProfessionalColorTable
        {
            public override Color ToolStripDropDownBackground { get { return Raised; } }
            public override Color MenuBorder { get { return Edge; } }
            public override Color MenuItemBorder { get { return Edge; } }
            public override Color MenuItemSelected { get { return Hover; } }
            public override Color MenuItemSelectedGradientBegin { get { return Hover; } }
            public override Color MenuItemSelectedGradientEnd { get { return Hover; } }
            public override Color ImageMarginGradientBegin { get { return Raised; } }
            public override Color ImageMarginGradientMiddle { get { return Raised; } }
            public override Color ImageMarginGradientEnd { get { return Raised; } }
            public override Color CheckBackground { get { return Selection; } }
            public override Color CheckSelectedBackground { get { return Green; } }
            public override Color CheckPressedBackground { get { return Green; } }
            public override Color SeparatorDark { get { return Line; } }
            public override Color SeparatorLight { get { return Raised; } }
        }

        private sealed class MonitorButton : Button
        {
            private readonly bool primary;
            private bool hover, down;

            internal MonitorButton(bool primary)
            {
                this.primary = primary;
                FlatStyle = FlatStyle.Flat;
                FlatAppearance.BorderSize = 0;
                UseVisualStyleBackColor = false;
                BackColor = primary ? Green : Raised;
                ForeColor = primary ? Back : MonitorTheme.Text;
                SetStyle(ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer, true);
            }

            public override Size GetPreferredSize(Size proposedSize)
            {
                var label = TextRenderer.MeasureText(Text, Font, Size.Empty, LabelFlags);
                return new Size(label.Width + Padding.Horizontal + 5, Font.Height + Padding.Vertical + 8);
            }

            protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); hover = true; Invalidate(); }
            protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); hover = down = false; Invalidate(); }
            protected override void OnMouseDown(MouseEventArgs e) { base.OnMouseDown(e); down = true; Invalidate(); }
            protected override void OnMouseUp(MouseEventArgs e) { base.OnMouseUp(e); down = false; Invalidate(); }

            protected override void OnPaint(PaintEventArgs e)
            {
                Color fill = !Enabled ? Surface : primary ? (down ? Color.FromArgb(95, 149, 0) :
                    hover ? Color.FromArgb(140, 207, 28) : Green) : (down ? Line : hover ? Hover : Raised);
                e.Graphics.Clear(fill);
                var bounds = new Rectangle(0, 0, Width - 1, Height - 1);
                using (var pen = new Pen(!Enabled ? Line : Focused && ShowFocusCues ? Green :
                                         primary ? fill : hover ? Disabled : Edge))
                    e.Graphics.DrawRectangle(pen, bounds);
                TextRenderer.DrawText(e.Graphics, Text, Font, ClientRectangle, Enabled ? ForeColor : Disabled,
                                      LabelFlags | TextFormatFlags.HorizontalCenter);
                if (Focused && ShowFocusCues && primary)
                    ControlPaint.DrawFocusRectangle(e.Graphics, Rectangle.Inflate(bounds, -3, -3), Back, Green);
            }
        }

        private sealed class MonitorPicker : ComboBox
        {
            internal MonitorPicker()
            {
                DropDownStyle = ComboBoxStyle.DropDownList;
                DrawMode = DrawMode.OwnerDrawFixed;
                FlatStyle = FlatStyle.Flat;
                ForeColor = MonitorTheme.Text;
                BackColor = Raised;
                SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
                         ControlStyles.OptimizedDoubleBuffer, true);
                ItemHeight = Font.Height + 5;
            }

            protected override void OnFontChanged(EventArgs e)
            {
                base.OnFontChanged(e);
                ItemHeight = Font.Height + 5;
            }

            protected override void OnPaint(PaintEventArgs e)
            {
                e.Graphics.Clear(Enabled ? Raised : Surface);
                var bounds = new Rectangle(0, 0, Width - 1, Height - 1);
                using (var pen = new Pen(Focused && ShowFocusCues ? Green : Enabled ? Edge : Line))
                    e.Graphics.DrawRectangle(pen, bounds);
                int pad = Math.Max(6, Font.Height / 2);
                int arrowX = Width - pad - 5, arrowY = Height / 2;
                var color = Enabled ? ForeColor : Disabled;
                TextRenderer.DrawText(e.Graphics, GetItemText(SelectedItem), Font,
                    new Rectangle(pad, 0, Math.Max(0, Width - 3 * pad - 5), Height), color, LabelFlags);
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                using (var pen = new Pen(Enabled ? Muted : Disabled, 1.4f))
                    e.Graphics.DrawLines(pen, new[] { new Point(arrowX - 3, arrowY - 1),
                        new Point(arrowX, arrowY + 2), new Point(arrowX + 3, arrowY - 1) });
            }

            protected override void OnSelectedIndexChanged(EventArgs e) { base.OnSelectedIndexChanged(e); Invalidate(); }
            protected override void OnGotFocus(EventArgs e) { base.OnGotFocus(e); Invalidate(); }
            protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); Invalidate(); }
            protected override void OnDrawItem(DrawItemEventArgs e)
            {
                if (e.Index < 0 || e.Index >= Items.Count) return;
                bool selected = (e.State & DrawItemState.Selected) != 0;
                using (var fill = new SolidBrush(selected ? Selection : Raised)) e.Graphics.FillRectangle(fill, e.Bounds);
                if (selected) {
                    using (var marker = new SolidBrush(Green))
                        e.Graphics.FillRectangle(marker, e.Bounds.X, e.Bounds.Y, 2, e.Bounds.Height);
                }
                var text = e.Bounds;
                text.Inflate(-6, 0);
                TextRenderer.DrawText(e.Graphics, GetItemText(Items[e.Index]), Font, text, ForeColor, LabelFlags);
                base.OnDrawItem(e);
            }
        }

        private sealed class RequestListView : ListView
        {
            [DllImport("user32.dll")]
            private static extern int GetWindowLong(IntPtr hwnd, int index);
            [DllImport("user32.dll")]
            private static extern bool ShowScrollBar(IntPtr hwnd, int bar, bool show);
            [DllImport("user32.dll")]
            private static extern bool EnableScrollBar(IntPtr hwnd, int bar, int arrows);
            [StructLayout(LayoutKind.Sequential)]
            private struct NotifyHeader { internal IntPtr Window, Id; internal int Code; }
            [StructLayout(LayoutKind.Sequential)]
            private struct PaintNotification { internal NotifyHeader Header; internal int Stage; internal IntPtr DC; }
            private readonly ImageList rowHeight = new ImageList();
            private readonly Font mono;
            private HeaderWindow header;
            private int hotRow = -1;
            private bool restoringScrollbar, scrollbarDisabled;

            internal RequestListView()
            {
                BackColor = Back;
                ForeColor = MonitorTheme.Text;
                BorderStyle = BorderStyle.None;
                OwnerDraw = true;
                DoubleBuffered = true;
                mono = new Font("Consolas", 9);
                rowHeight.ImageSize = new Size(1, Math.Max(26, Font.Height + 9));
                SmallImageList = rowHeight;
            }

            protected override void OnFontChanged(EventArgs e)
            {
                base.OnFontChanged(e);
                if (rowHeight != null) rowHeight.ImageSize = new Size(1, Math.Max(26, Font.Height + 9));
            }

            protected override void OnHandleCreated(EventArgs e)
            {
                base.OnHandleCreated(e);
                SetWindowTheme(Handle, "DarkMode_Explorer", null);
                IntPtr hwnd = SendMessage(Handle, 0x101f, IntPtr.Zero, IntPtr.Zero); // LVM_GETHEADER
                if (hwnd != IntPtr.Zero) header = new HeaderWindow(hwnd, this);
            }

            protected override void OnHandleDestroyed(EventArgs e)
            {
                if (header != null) { header.ReleaseHandle(); header = null; }
                base.OnHandleDestroyed(e);
            }

            protected override void WndProc(ref Message m)
            {
                base.WndProc(ref m);
                if (m.Msg == 0x0005 || m.Msg == 0x000f || m.Msg == 0x0018 ||
                    (m.Msg == 0x000b && m.WParam != IntPtr.Zero)) // size, paint, show, or EndUpdate
                    KeepVerticalScrollbar();
                if (m.Msg != 0x204e || m.LParam == IntPtr.Zero || !IsHandleCreated) return; // OCM_NOTIFY
                var headerInfo = (NotifyHeader)Marshal.PtrToStructure(m.LParam, typeof(NotifyHeader));
                if (headerInfo.Window != Handle || headerInfo.Code != -12) return; // NM_CUSTOMDRAW
                var paint = (PaintNotification)Marshal.PtrToStructure(m.LParam, typeof(PaintNotification));
                if (paint.Stage == 1) {
                    m.Result = new IntPtr(m.Result.ToInt64() | 0x10); // CDRF_NOTIFYPOSTPAINT
                } else if (paint.Stage == 2) {
                    // Explorer draws column guides even past the last request.
                    // Paint only unused client space, leaving the native scrollbars intact.
                    int bottom = Items.Count == 0 ? 0 : GetItemRect(Items.Count - 1).Bottom;
                    if (header != null) bottom = Math.Max(bottom, header.Height);
                    if (bottom < ClientSize.Height) {
                        using (var g = Graphics.FromHdc(paint.DC))
                        using (var fill = new SolidBrush(BackColor))
                            g.FillRectangle(fill, 0, bottom, ClientSize.Width, ClientSize.Height - bottom);
                    }
                }
            }

            private void KeepVerticalScrollbar()
            {
                // The list-view removes WS_VSCROLL whenever every item fits.
                if (restoringScrollbar || !IsHandleCreated) return;
                bool hidden = (GetWindowLong(Handle, -16) & 0x00200000) == 0;
                int page = SendMessage(Handle, 0x1028, IntPtr.Zero, IntPtr.Zero).ToInt32(); // LVM_GETCOUNTPERPAGE
                bool disabled = Items.Count <= page;
                if (!hidden && disabled == scrollbarDisabled) return;
                restoringScrollbar = true;
                try {
                    if (hidden) ShowScrollBar(Handle, 1, true);
                    EnableScrollBar(Handle, 1, disabled ? 3 : 0); // SB_VERT: ESB_DISABLE_BOTH or ESB_ENABLE_BOTH
                    scrollbarDisabled = disabled;
                } finally { restoringScrollbar = false; }
            }

            protected override void OnDrawColumnHeader(DrawListViewColumnHeaderEventArgs e)
            {
                var b = e.Bounds;
                using (var fill = new SolidBrush(Header)) e.Graphics.FillRectangle(fill, b);
                using (var line = new Pen(Line)) e.Graphics.DrawLine(line, b.Left, b.Bottom - 1, b.Right, b.Bottom - 1);
                b.Inflate(-8, 0);
                TextRenderer.DrawText(e.Graphics, e.Header.Text, Font, b, Muted,
                    LabelFlags | (e.ColumnIndex >= 2 ? TextFormatFlags.Right : TextFormatFlags.Left));
            }

            private void HotRow(int index)
            {
                if (index == hotRow) return;
                int previous = hotRow;
                hotRow = index;
                if (previous >= 0 && previous < Items.Count) Invalidate(Items[previous].Bounds);
                if (index >= 0) Invalidate(Items[index].Bounds);
            }

            protected override void OnMouseMove(MouseEventArgs e)
            {
                base.OnMouseMove(e);
                var item = GetItemAt(e.X, e.Y);
                HotRow(item == null ? -1 : item.Index);
            }

            protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); HotRow(-1); }

            protected override void OnDrawSubItem(DrawListViewSubItemEventArgs e)
            {
                bool selected = e.Item.Selected;
                Color fill = selected ? Selection : e.ItemIndex == hotRow ? Raised :
                    e.ItemIndex % 2 == 0 ? Back : Color.FromArgb(28, 28, 28);
                var b = e.Bounds;
                using (var brush = new SolidBrush(fill)) e.Graphics.FillRectangle(brush, b);
                using (var pen = new Pen(RowRule)) e.Graphics.DrawLine(pen, b.Left, b.Bottom - 1, b.Right, b.Bottom - 1);
                if (e.ColumnIndex == 0 && selected) {
                    using (var brush = new SolidBrush(Green)) e.Graphics.FillRectangle(brush, b.Left, b.Top, 2, b.Height);
                }
                b.Inflate(-8, 0);
                var text = e.SubItem.Text;
                var color = e.ColumnIndex == 4 ? Color.FromArgb(189, 209, 158) : ForeColor;
                if (e.ColumnIndex == 1 && text.Length > 0) {
                    switch (text.ToLowerInvariant()) {
                        case "completed": color = Color.FromArgb(161, 185, 140); break;
                        case "failed": color = Color.FromArgb(213, 148, 140); break;
                        case "pending": case "queued": color = Color.FromArgb(192, 176, 124); break;
                        case "decode": case "prefill": color = Color.FromArgb(176, 196, 210); break;
                        default: color = Muted; break;
                    }
                    int dot = Math.Max(4, Font.Height / 3);
                    using (var brush = new SolidBrush(color)) {
                        e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                        e.Graphics.FillEllipse(brush, b.Left, b.Top + (b.Height - dot) / 2, dot, dot);
                    }
                    b.X += dot + 6; b.Width = Math.Max(0, b.Width - dot - 6);
                }
                TextRenderer.DrawText(e.Graphics, text, e.ColumnIndex == 1 ? Font : mono, b, color,
                    LabelFlags | (e.ColumnIndex >= 2 ? TextFormatFlags.Right : TextFormatFlags.Left));
            }

            protected override void Dispose(bool disposing)
            {
                base.Dispose(disposing);
                if (disposing) { mono.Dispose(); rowHeight.Dispose(); }
            }
        }

        // The common-control header owner-draws individual columns only. Cover its
        // trailing blank area too when the window is wider than all the columns.
        private sealed class HeaderWindow : NativeWindow
        {
            [StructLayout(LayoutKind.Sequential)]
            private struct Rect { internal int Left, Top, Right, Bottom; }
            [DllImport("user32.dll")]
            private static extern bool GetClientRect(IntPtr hwnd, out Rect bounds);
            [DllImport("user32.dll", EntryPoint = "SendMessageW")]
            private static extern IntPtr GetItemRect(IntPtr hwnd, int message, IntPtr column, out Rect bounds);
            private readonly ListView list;

            internal HeaderWindow(IntPtr hwnd, ListView list)
            {
                this.list = list;
                AssignHandle(hwnd);
            }

            internal int Height
            {
                get { Rect bounds; return GetClientRect(Handle, out bounds) ? bounds.Bottom : 0; }
            }

            protected override void WndProc(ref Message m)
            {
                base.WndProc(ref m);
                if (m.Msg != 0x000f && m.Msg != 0x0318) return; // WM_PAINT / WM_PRINTCLIENT
                Rect client, item;
                if (!GetClientRect(Handle, out client)) return;
                int left = 0;
                for (int i = 0; i < list.Columns.Count; i++) {
                    if (GetItemRect(Handle, 0x1207, (IntPtr)i, out item) != IntPtr.Zero)
                        left = Math.Max(left, item.Right);
                }
                if (left >= client.Right) return;
                using (var g = m.Msg == 0x0318 && m.WParam != IntPtr.Zero ?
                           Graphics.FromHdc(m.WParam) : Graphics.FromHwnd(Handle))
                using (var line = new Pen(Line))
                using (var fill = new SolidBrush(Header)) {
                    g.FillRectangle(fill, left, 0, client.Right - left, client.Bottom);
                    g.DrawLine(line, left, client.Bottom - 1, client.Right, client.Bottom - 1);
                }
            }
        }
    }
}
