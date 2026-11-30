from __future__ import annotations

import calendar
import os
import threading
import tkinter as tk
import traceback
from datetime import date, datetime
from pathlib import Path
from tkinter import font as tkfont
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Callable

from predict_explainable import (
    DEFAULT_A18_DIR,
    DEFAULT_B8_DIR,
    DEFAULT_B14_DIR,
    DEFAULT_C3_DIR,
    DEFAULT_C4_DIR,
    DEFAULT_DATA_PATH,
    DEFAULT_STOCK_MASTER_PATH,
    ExplainablePredictor,
    render_text_report,
    save_outputs,
)


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_SAVE_DIR = ROOT_DIR / "results" / "thesis_pipeline" / "ui_predictions"


def enable_high_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        user32 = ctypes.windll.user32
        shcore = getattr(ctypes.windll, "shcore", None)
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            return
        if shcore is not None and hasattr(shcore, "SetProcessDpiAwareness"):
            # PROCESS_PER_MONITOR_DPI_AWARE
            shcore.SetProcessDpiAwareness(2)
            return
        if hasattr(user32, "SetProcessDPIAware"):
            user32.SetProcessDPIAware()
    except Exception:
        return


class ScrollableFrame(tk.Frame):
    def __init__(self, master: tk.Widget, bg: str) -> None:
        super().__init__(master, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0, relief="flat")
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", self._bind_mousewheel)
        self.canvas.bind("<Leave>", self._unbind_mousewheel)

    def _on_inner_configure(self, event: tk.Event) -> None:
        del event
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self.window_id, width=event.width)

    def _bind_mousewheel(self, event: tk.Event) -> None:
        del event
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_mousewheel(self, event: tk.Event) -> None:
        del event
        self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event: tk.Event) -> None:
        self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def scroll_to_top(self) -> None:
        self.canvas.yview_moveto(0.0)


class ToggleSwitch(tk.Frame):
    def __init__(
        self,
        master: tk.Widget,
        *,
        title: str,
        description: str,
        variable: tk.BooleanVar,
        colors: dict[str, str],
        fonts: dict[str, str],
    ) -> None:
        super().__init__(master, bg=colors["surface"])
        self.colors = colors
        self.fonts = fonts
        self.variable = variable
        self.enabled = True

        self.columnconfigure(0, weight=1)

        text_wrap = tk.Frame(self, bg=colors["surface"])
        text_wrap.grid(row=0, column=0, sticky="ew")
        text_wrap.columnconfigure(0, weight=1)

        self.title_label = tk.Label(
            text_wrap,
            text=title,
            bg=colors["surface"],
            fg=colors["ink"],
            anchor="w",
            font=(fonts["heading"], 10, "bold"),
        )
        self.title_label.grid(row=0, column=0, sticky="w")

        self.desc_label = tk.Label(
            text_wrap,
            text=description,
            bg=colors["surface"],
            fg=colors["muted"],
            anchor="w",
            justify="left",
            wraplength=220,
            font=(fonts["body"], 8),
        )
        self.desc_label.grid(row=1, column=0, sticky="w", pady=(4, 0))

        self.switch = tk.Canvas(
            self,
            width=52,
            height=30,
            bg=colors["surface"],
            bd=0,
            highlightthickness=0,
            cursor="hand2",
        )
        self.switch.grid(row=0, column=1, rowspan=2, padx=(12, 0), sticky="e")
        self.variable.trace_add("write", self._redraw)

        for widget in (self, text_wrap, self.title_label, self.desc_label, self.switch):
            widget.bind("<Button-1>", self._toggle)

        self._redraw()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.switch.configure(cursor="hand2" if enabled else "arrow")
        self._redraw()

    def _toggle(self, event: tk.Event) -> None:
        del event
        if not self.enabled:
            return
        self.variable.set(not self.variable.get())

    def _draw_round_track(self, fill: str) -> None:
        self.switch.create_oval(2, 2, 28, 28, fill=fill, outline=fill)
        self.switch.create_rectangle(15, 2, 37, 28, fill=fill, outline=fill)
        self.switch.create_oval(24, 2, 50, 28, fill=fill, outline=fill)

    def _redraw(self, *_args: object) -> None:
        on = bool(self.variable.get())
        if self.enabled:
            track = self.colors["teal"] if on else "#c7d0db"
            knob = "#ffffff"
            title_fg = self.colors["ink"]
            desc_fg = self.colors["muted"]
        else:
            track = "#dce3ea"
            knob = "#f4f6f8"
            title_fg = "#98a2af"
            desc_fg = "#b0b8c1"

        self.title_label.configure(fg=title_fg)
        self.desc_label.configure(fg=desc_fg)
        self.switch.delete("all")
        self._draw_round_track(track)
        knob_x = 25 if on else 3
        self.switch.create_oval(knob_x, 3, knob_x + 24, 27, fill=knob, outline=knob)


class DatePickerPanel(tk.Frame):
    def __init__(
        self,
        master: tk.Widget,
        *,
        colors: dict[str, str],
        fonts: dict[str, str],
        on_select: Callable[[str], None],
        on_close: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(master, bg=colors["line"], highlightthickness=0, bd=0)
        self.colors = colors
        self.fonts = fonts
        self.on_select = on_select
        self.on_close = on_close
        self.visible = False
        self.anchor_widget: tk.Widget | None = None
        self.panel_min_width = 410
        self.stock_label = ""
        self.available_lookup: dict[date, bool] = {}
        self.available_dates_sorted: list[date] = []
        self.text_dates: set[date] = set()
        self.selected_day: date | None = None
        self.cursor_month = date.today().replace(day=1)
        self.min_month = self.cursor_month
        self.max_month = self.cursor_month
        self.calendar = calendar.Calendar(firstweekday=0)

        self._build_shell()

    def _build_shell(self) -> None:
        shell = tk.Frame(self, bg=self.colors["surface"], padx=18, pady=16)
        shell.pack(fill="both", expand=True, padx=1, pady=1)
        shell.columnconfigure(0, weight=1)

        header = tk.Frame(shell, bg=self.colors["surface"])
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        tk.Label(
            header,
            text="交易日日历",
            bg=self.colors["surface"],
            fg=self.colors["ink"],
            font=(self.fonts["heading"], 13, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self.close_btn = tk.Button(
            header,
            text="收起",
            command=self.close,
            relief="flat",
            bd=0,
            cursor="hand2",
            bg=self.colors["surface_soft"],
            fg=self.colors["navy"],
            activebackground=self.colors["navy_mist"],
            activeforeground=self.colors["navy"],
            font=(self.fonts["body"], 9, "bold"),
            padx=10,
            pady=5,
        )
        self.close_btn.grid(row=0, column=1, sticky="e")

        self.stock_label_widget = tk.Label(
            shell,
            text="",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=(self.fonts["body"], 9),
            anchor="w",
            justify="left",
            wraplength=300,
        )
        self.stock_label_widget.grid(row=1, column=0, sticky="ew", pady=(6, 12))

        meta = tk.Frame(shell, bg=self.colors["surface"])
        meta.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        meta.columnconfigure(0, weight=1)

        self.month_label = tk.Label(
            meta,
            text="",
            bg=self.colors["surface"],
            fg=self.colors["ink"],
            font=(self.fonts["heading"], 15, "bold"),
            anchor="w",
        )
        self.month_label.grid(row=0, column=0, sticky="w")

        nav = tk.Frame(meta, bg=self.colors["surface"])
        nav.grid(row=0, column=1, sticky="e")
        self.prev_btn = tk.Button(
            nav,
            text="<",
            command=lambda: self._shift_month(-1),
            relief="flat",
            bd=0,
            cursor="hand2",
            bg=self.colors["surface_soft"],
            fg=self.colors["navy"],
            activebackground=self.colors["navy_mist"],
            activeforeground=self.colors["navy"],
            font=(self.fonts["heading"], 10, "bold"),
            padx=10,
            pady=5,
            width=2,
        )
        self.prev_btn.pack(side="left", padx=(0, 6))
        self.next_btn = tk.Button(
            nav,
            text=">",
            command=lambda: self._shift_month(1),
            relief="flat",
            bd=0,
            cursor="hand2",
            bg=self.colors["surface_soft"],
            fg=self.colors["navy"],
            activebackground=self.colors["navy_mist"],
            activeforeground=self.colors["navy"],
            font=(self.fonts["heading"], 10, "bold"),
            padx=10,
            pady=5,
            width=2,
        )
        self.next_btn.pack(side="left")

        self.meta_label = tk.Label(
            shell,
            text="",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=(self.fonts["body"], 8),
            anchor="w",
        )
        self.meta_label.grid(row=3, column=0, sticky="w", pady=(0, 10))

        weekdays = tk.Frame(shell, bg=self.colors["surface"])
        weekdays.grid(row=4, column=0, sticky="ew")
        for idx, label in enumerate(["一", "二", "三", "四", "五", "六", "日"]):
            weekdays.columnconfigure(idx, weight=1)
            tk.Label(
                weekdays,
                text=label,
                bg=self.colors["surface"],
                fg=self.colors["ink_soft"],
                font=(self.fonts["heading"], 9, "bold"),
                width=4,
                pady=4,
            ).grid(row=0, column=idx, sticky="nsew")

        self.grid_body = tk.Frame(shell, bg=self.colors["surface"])
        self.grid_body.grid(row=5, column=0, sticky="nsew")
        for idx in range(7):
            self.grid_body.columnconfigure(idx, weight=1, uniform="calendar")

    def _parse_date(self, raw: str) -> date | None:
        try:
            return datetime.strptime(raw, "%Y-%m-%d").date()
        except ValueError:
            return None

    def update_context(self, stock_label: str, selected_date: str, available_dates: dict[str, bool]) -> None:
        self.stock_label = stock_label
        self.available_lookup = {
            datetime.strptime(date_str, "%Y-%m-%d").date(): bool(has_text)
            for date_str, has_text in available_dates.items()
        }
        self.available_dates_sorted = sorted(self.available_lookup)
        self.text_dates = {day for day, has_text in self.available_lookup.items() if has_text}
        self.selected_day = self._parse_date(selected_date)
        if self.selected_day not in self.available_lookup and self.available_dates_sorted:
            self.selected_day = self.available_dates_sorted[-1]
        reference_day = self.selected_day or (self.available_dates_sorted[-1] if self.available_dates_sorted else date.today())
        self.cursor_month = reference_day.replace(day=1)
        self.min_month = self.available_dates_sorted[0].replace(day=1) if self.available_dates_sorted else self.cursor_month
        self.max_month = self.available_dates_sorted[-1].replace(day=1) if self.available_dates_sorted else self.cursor_month
        self.stock_label_widget.configure(text=f"{self.stock_label} | 金点表示该日存在文本公告")
        self._render_month()

    def open(self) -> None:
        if self.anchor_widget is None:
            return
        self._place_near_anchor()
        self.lift()
        self.visible = True

    def close(self) -> None:
        if self.visible:
            self.place_forget()
            self.visible = False
        if self.on_close is not None:
            self.on_close()

    def set_anchor(self, anchor: tk.Widget) -> None:
        self.anchor_widget = anchor
        if self.visible:
            self._place_near_anchor()

    def _place_near_anchor(self) -> None:
        if self.anchor_widget is None:
            return
        host = self.master
        host.update_idletasks()
        self.anchor_widget.update_idletasks()
        self.update_idletasks()

        panel_width = max(self.panel_min_width, self.winfo_reqwidth())
        panel_height = self.winfo_reqheight()

        host_root_x = host.winfo_rootx()
        host_root_y = host.winfo_rooty()
        host_width = max(host.winfo_width(), panel_width + 32)
        host_height = max(host.winfo_height(), panel_height + 32)

        x = self.anchor_widget.winfo_rootx() - host_root_x
        y = self.anchor_widget.winfo_rooty() - host_root_y + self.anchor_widget.winfo_height() + 8

        if x + panel_width > host_width - 18:
            x = max(18, host_width - panel_width - 18)

        if y + panel_height > host_height - 18:
            y = self.anchor_widget.winfo_rooty() - host_root_y - panel_height - 8

        x = max(18, min(x, host_width - panel_width - 18))
        y = max(18, min(y, host_height - panel_height - 18))

        self.place(x=x, y=y, width=panel_width, height=panel_height)

    def _shift_month(self, delta: int) -> None:
        month = self.cursor_month.month + delta
        year = self.cursor_month.year
        if month < 1:
            month = 12
            year -= 1
        elif month > 12:
            month = 1
            year += 1
        candidate = date(year, month, 1)
        if candidate < self.min_month or candidate > self.max_month:
            return
        self.cursor_month = candidate
        self._render_month()

    def _render_month(self) -> None:
        for child in self.grid_body.winfo_children():
            child.destroy()
        self.month_label.configure(text=f"{self.cursor_month.year}年{self.cursor_month.month}月")
        self.meta_label.configure(
            text=f"可选交易日 {len(self.available_dates_sorted)} 个  |  含文本公告 {len(self.text_dates)} 个"
        )
        prev_state = tk.NORMAL if self.cursor_month > self.min_month else tk.DISABLED
        next_state = tk.NORMAL if self.cursor_month < self.max_month else tk.DISABLED
        self.prev_btn.configure(state=prev_state, cursor="hand2" if prev_state == tk.NORMAL else "arrow")
        self.next_btn.configure(state=next_state, cursor="hand2" if next_state == tk.NORMAL else "arrow")

        weeks = self.calendar.monthdatescalendar(self.cursor_month.year, self.cursor_month.month)
        for row_idx in range(max(6, len(weeks))):
            self.grid_body.rowconfigure(row_idx, weight=1)
            week = weeks[row_idx] if row_idx < len(weeks) else []
            for col_idx in range(7):
                day_value = week[col_idx] if col_idx < len(week) else None
                self._build_day_cell(row_idx, col_idx, day_value)

    def _build_day_cell(self, row_idx: int, col_idx: int, day_value: date | None) -> None:
        in_month = bool(day_value and day_value.month == self.cursor_month.month)
        is_available = bool(day_value and day_value in self.available_lookup)
        has_text = bool(day_value and self.available_lookup.get(day_value, False))
        is_selected = bool(day_value and day_value == self.selected_day and is_available)

        bg = self.colors["surface"]
        fg = self.colors["ink"]
        border = self.colors["line_soft"]
        marker = self.colors["gold"]
        cursor = "hand2" if is_available else "arrow"

        if not day_value:
            bg = "#fafbfd"
            fg = "#cad2dd"
            border = "#eef2f6"
        elif not in_month:
            bg = "#f8fafc"
            fg = "#c5ced8"
            border = "#eef2f6"
        elif not is_available:
            bg = self.colors["surface_soft"]
            fg = "#a3afbf"
        elif is_selected:
            bg = self.colors["navy"]
            fg = "#fbf7ef"
            border = self.colors["navy"]
            marker = "#f8f1de"

        cell = tk.Frame(
            self.grid_body,
            bg=bg,
            width=48,
            height=54,
            highlightthickness=1,
            highlightbackground=border,
            cursor=cursor,
        )
        cell.grid(row=row_idx, column=col_idx, padx=3, pady=3, sticky="nsew")
        cell.grid_propagate(False)

        number = tk.Label(
            cell,
            text=str(day_value.day) if day_value else "",
            bg=bg,
            fg=fg,
            font=(self.fonts["heading"], 12, "bold" if is_available else "normal"),
            anchor="center",
        )
        number.pack(fill="x", pady=(9, 3))

        marker_wrap = tk.Frame(cell, bg=bg)
        marker_wrap.pack(expand=True)
        if has_text:
            dot = tk.Canvas(marker_wrap, width=12, height=12, bg=bg, highlightthickness=0, bd=0)
            dot.create_oval(2, 2, 10, 10, fill=marker, outline=marker)
            dot.pack()
            dot.bind("<Button-1>", lambda event, value=day_value: self._choose(value))
        elif is_available:
            tk.Label(
                marker_wrap,
                text="样本日",
                bg=bg,
                fg="#d7dde7" if is_selected else self.colors["muted"],
                font=(self.fonts["body"], 7),
            ).pack()

        if is_available and day_value:
            for widget in (cell, number, marker_wrap):
                widget.bind("<Button-1>", lambda event, value=day_value: self._choose(value))

    def _choose(self, value: date) -> None:
        self.selected_day = value
        self.on_select(value.strftime("%Y-%m-%d"))
        self._render_month()


class ExplainableUI(tk.Tk):
    def __init__(self) -> None:
        enable_high_dpi_awareness()
        super().__init__()
        self._configure_display_density()
        self.title("AlphaScope | 单股趋势预测与解释终端")
        self.geometry("1480x930")
        self.minsize(1280, 840)

        self.colors = {
            "bg": "#eef2f7",
            "surface": "#ffffff",
            "surface_alt": "#f7f9fc",
            "surface_soft": "#f3f6fb",
            "ink": "#172033",
            "ink_soft": "#27344b",
            "muted": "#4e5f77",
            "line": "#d2dbe7",
            "line_soft": "#e0e7f0",
            "navy": "#12263f",
            "navy_soft": "#1b3658",
            "navy_mist": "#dbe7f4",
            "gold": "#b98b43",
            "gold_soft": "#f5ebd6",
            "teal": "#2c6c74",
            "teal_soft": "#def0f2",
            "green": "#1f7a56",
            "green_soft": "#dcefe7",
            "red": "#9a4350",
            "red_soft": "#f5dde1",
            "amber": "#a06c20",
            "amber_soft": "#f8edd1",
        }
        self.fonts: dict[str, str] = {}
        self._resolve_fonts()
        self._configure_root()
        self._configure_ttk_styles()

        self.predictor: ExplainablePredictor | None = None
        self.stock_display_to_id: dict[str, str] = {}
        self.stock_search_index: dict[str, str] = {}
        self.stock_display_values: list[str] = []
        self.stock_dates: dict[str, list[str]] = {}
        self.stock_date_flags: dict[str, dict[str, bool]] = {}
        self.last_output_dir = DEFAULT_SAVE_DIR

        self.status_var = tk.StringVar(value="正在加载模型与数据")
        self.stock_var = tk.StringVar()
        self.date_var = tk.StringVar()
        self.date_display_var = tk.StringVar(value="请选择股票后再选择日期")
        self.stock_hint_var = tk.StringVar(value="模型加载后可输入代码、名称快速检索。")
        self.date_lead_var = tk.StringVar(value="请先选择股票，再从日历中选择样本内交易日。")
        self.date_meta_var = tk.StringVar(value="尚未选择交易日")
        self.use_llm_expl_var = tk.BooleanVar(value=True)
        self.use_live_refiner_var = tk.BooleanVar(value=False)
        self.use_online_info_var = tk.BooleanVar(value=True)
        self.output_path_var = tk.StringVar(value=str(DEFAULT_SAVE_DIR))

        self.hero_kicker_var = tk.StringVar(value="结果尚未生成")
        self.hero_title_var = tk.StringVar(value="等待开始分析")
        self.hero_meta_var = tk.StringVar(value="请先在左侧选择股票和交易日，然后点击顶部主按钮。")
        self.hero_summary_var = tk.StringVar(value="系统会基于价格模型、文本修正、行业快照和在线资讯输出一条结构化解释链。")
        self.quick_rule_var = tk.StringVar(value="规则 -")
        self.quick_conf_var = tk.StringVar(value="置信度 -")
        self.quick_margin_var = tk.StringVar(value="边际 -")
        self.quick_entropy_var = tk.StringVar(value="熵 -")
        self.prob_lead_var = tk.StringVar(value="生成结果后，这里会展示三分类概率结构。")

        self.toggle_rows: list[ToggleSwitch] = []
        self.reference_news_expanded = False

        self._build_layout()
        self.bind("<Configure>", self._on_root_configure)
        self._set_status("busy", "正在加载模型与数据")
        self._set_controls_enabled(False)
        self._render_idle_state(
            "结果尚未生成",
            "等待开始分析",
            "请先在左侧选择股票和交易日，然后点击顶部主按钮。",
            "系统会基于价格模型、文本修正、行业快照和在线资讯输出一条结构化解释链。",
        )
        self._load_predictor_async()

    def _resolve_fonts(self) -> None:
        families = set(tkfont.families())

        def pick(*candidates: str) -> str:
            for name in candidates:
                if name in families:
                    return name
            return "Microsoft YaHei UI"

        self.fonts = {
            "display": pick("Microsoft YaHei UI", "Segoe UI Semibold", "Segoe UI Variable Display", "Bahnschrift SemiBold"),
            "heading": pick("Microsoft YaHei UI", "Segoe UI Semibold", "Segoe UI Variable Text Semibold", "Bahnschrift"),
            "body": pick("Microsoft YaHei UI", "Segoe UI", "Segoe UI Variable Text", "Yu Gothic UI"),
            "mono": pick("Cascadia Code", "Consolas", "Microsoft YaHei UI"),
        }

    def _configure_display_density(self) -> None:
        try:
            dpi = 96
            if os.name == "nt":
                import ctypes

                user32 = ctypes.windll.user32
                hwnd = self.winfo_id()
                if hasattr(user32, "GetDpiForWindow"):
                    dpi = int(user32.GetDpiForWindow(hwnd))
                elif hasattr(user32, "GetDpiForSystem"):
                    dpi = int(user32.GetDpiForSystem())
            scaling = max(1.0, dpi / 72.0)
            self.tk.call("tk", "scaling", scaling)
        except Exception:
            return

    def _configure_root(self) -> None:
        self.configure(bg=self.colors["bg"])
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.option_add("*TCombobox*Listbox.font", (self.fonts["body"], 10))
        self.option_add("*TCombobox*Listbox.background", self.colors["surface"])
        self.option_add("*TCombobox*Listbox.foreground", self.colors["ink"])
        self.option_add("*TCombobox*Listbox.selectBackground", "#1f5ea8")
        self.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "App.TCombobox",
            fieldbackground=self.colors["surface"],
            background=self.colors["surface"],
            foreground=self.colors["ink"],
            bordercolor=self.colors["line"],
            lightcolor=self.colors["line"],
            darkcolor=self.colors["line"],
            arrowcolor=self.colors["navy"],
            padding=10,
        )
        style.map(
            "App.TCombobox",
            fieldbackground=[("readonly", self.colors["surface"])],
            foreground=[("readonly", self.colors["ink"])],
        )
        style.configure(
            "Busy.Horizontal.TProgressbar",
            troughcolor="#274467",
            background=self.colors["gold"],
            bordercolor="#274467",
            lightcolor=self.colors["gold"],
            darkcolor=self.colors["gold"],
        )
        for alias, color in {
            "Down": self.colors["red"],
            "Neutral": self.colors["amber"],
            "Up": self.colors["green"],
        }.items():
            style.configure(
                f"{alias}.Horizontal.TProgressbar",
                troughcolor="#e8edf4",
                background=color,
                bordercolor="#e8edf4",
                lightcolor=color,
                darkcolor=color,
                thickness=10,
            )

    def _build_layout(self) -> None:
        self.header = self._build_header()
        self.header.grid(row=0, column=0, sticky="ew", padx=18, pady=(18, 12))

        body = tk.Frame(self, bg=self.colors["bg"])
        body.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 18))
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self.sidebar = tk.Frame(body, bg=self.colors["bg"], width=360)
        self.sidebar.grid(row=0, column=0, sticky="nsw", padx=(0, 18))
        self.sidebar.grid_propagate(False)

        self.result_host = tk.Frame(body, bg=self.colors["bg"])
        self.result_host.grid(row=0, column=1, sticky="nsew")
        self.result_host.columnconfigure(0, weight=1)
        self.result_host.rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_result_area()

    def _build_header(self) -> tk.Frame:
        header = tk.Frame(self, bg=self.colors["navy"], height=108)

        content = tk.Frame(header, bg=self.colors["navy"])
        content.pack(fill="both", expand=True, padx=26, pady=(16, 10))
        content.columnconfigure(0, weight=1)

        left = tk.Frame(content, bg=self.colors["navy"])
        left.grid(row=0, column=0, sticky="w")

        tk.Label(
            left,
            text="A-SHARE RESEARCH TERMINAL",
            bg=self.colors["navy"],
            fg="#d6c29b",
            font=(self.fonts["heading"], 9, "bold"),
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            left,
            text="单股趋势预测与解释终端",
            bg=self.colors["navy"],
            fg="#f7f4ef",
            font=(self.fonts["display"], 20, "bold"),
            anchor="w",
        ).pack(anchor="w", pady=(4, 2))
        tk.Label(
            left,
            text="保留原有预测逻辑，以结构化结果链展示价格、文本、行业与在线资讯证据。",
            bg=self.colors["navy"],
            fg="#b7c4d6",
            font=(self.fonts["body"], 10),
            anchor="w",
        ).pack(anchor="w")

        right = tk.Frame(content, bg=self.colors["navy"])
        right.grid(row=0, column=1, sticky="e")

        self.status_badge = tk.Label(
            right,
            textvariable=self.status_var,
            bg="#233b5e",
            fg="#f6f2ea",
            font=(self.fonts["heading"], 10, "bold"),
            padx=14,
            pady=7,
        )
        self.status_badge.grid(row=0, column=0, sticky="e", padx=(0, 12))

        self.action_btn = tk.Button(
            right,
            text="生成预测与解释",
            command=self._predict_async,
            relief="flat",
            bd=0,
            cursor="hand2",
            bg=self.colors["gold"],
            fg="#ffffff",
            activebackground="#9c7236",
            activeforeground="#ffffff",
            font=(self.fonts["heading"], 11, "bold"),
            padx=22,
            pady=11,
        )
        self.action_btn.grid(row=0, column=1, sticky="e")

        bar_wrap = tk.Frame(header, bg=self.colors["navy"])
        bar_wrap.pack(fill="x", padx=26, pady=(0, 12))
        self.activity = ttk.Progressbar(bar_wrap, style="Busy.Horizontal.TProgressbar", mode="indeterminate")
        self.activity.pack(fill="x")
        return header

    def _build_sidebar(self) -> None:
        config_outer, config_body = self._panel(self.sidebar, tone="surface", pad=18)
        config_outer.pack(fill="x", pady=(0, 14))
        self._panel_title(
            config_body,
            "参数配置",
            "使用统一的单样本入口，不修改任何原有业务字段与预测逻辑。",
        )
        self._build_query_form(config_body)

        option_outer, option_body = self._panel(self.sidebar, tone="surface_alt", pad=18)
        option_outer.pack(fill="x", pady=(0, 14))
        self._panel_title(
            option_body,
            "增强模块",
            "这些选项只影响解释层与附加证据，不改变核心模型定义。",
        )
        self._build_switches(option_body)

        output_outer, output_body = self._panel(self.sidebar, tone="surface", pad=18)
        output_outer.pack(fill="x")
        self._panel_title(
            output_body,
            "结果输出",
            "预测成功后会同步写入 JSON 与 TXT，便于保存截图、答辩演示和复核。",
        )
        tk.Label(
            output_body,
            textvariable=self.output_path_var,
            bg=output_body["bg"],
            fg=self.colors["muted"],
            justify="left",
            wraplength=270,
            font=(self.fonts["body"], 9),
            anchor="w",
        ).pack(fill="x", pady=(0, 14))
        self.output_btn = tk.Button(
            output_body,
            text="打开结果目录",
            command=self._open_output_dir,
            relief="flat",
            bd=0,
            cursor="hand2",
            bg=self.colors["navy_mist"],
            fg=self.colors["navy"],
            activebackground="#cadcee",
            activeforeground=self.colors["navy"],
            font=(self.fonts["body"], 10, "bold"),
            padx=16,
            pady=10,
        )
        self.output_btn.pack(anchor="w")

    def _build_query_form(self, parent: tk.Widget) -> None:
        form = tk.Frame(parent, bg=parent["bg"])
        form.pack(fill="x")

        self._field_block(form, "股票标的", "从当前 100 只样本股中选择一个研究对象，可直接输入代码或名称检索。")
        self.stock_combo = ttk.Combobox(
            form,
            textvariable=self.stock_var,
            state="normal",
            style="App.TCombobox",
            width=34,
        )
        self.stock_combo.pack(fill="x", pady=(6, 6))
        self.stock_combo.bind("<<ComboboxSelected>>", self._on_stock_selected)
        self.stock_combo.bind("<KeyRelease>", self._on_stock_search)
        self.stock_combo.bind("<Return>", self._commit_stock_search)
        tk.Label(
            form,
            textvariable=self.stock_hint_var,
            bg=form["bg"],
            fg=self.colors["muted"],
            anchor="w",
            justify="left",
            wraplength=280,
            font=(self.fonts["body"], 8),
        ).pack(fill="x", pady=(0, 16))

        self._field_block(form, "交易日期", "使用日历选择样本内交易日，金点会标出存在文本公告的日期。")
        self.date_shell = tk.Frame(
            form,
            bg=self.colors["surface"],
            highlightthickness=1,
            highlightbackground=self.colors["line"],
            padx=14,
            pady=12,
        )
        self.date_shell.pack(fill="x", pady=(6, 0))
        self.date_shell.columnconfigure(0, weight=1)

        date_copy = tk.Frame(self.date_shell, bg=self.colors["surface"])
        date_copy.grid(row=0, column=0, sticky="ew")
        date_copy.columnconfigure(0, weight=1)

        self.date_value_label = tk.Label(
            date_copy,
            textvariable=self.date_display_var,
            bg=self.colors["surface"],
            fg=self.colors["ink"],
            anchor="w",
            justify="left",
            font=(self.fonts["heading"], 12, "bold"),
        )
        self.date_value_label.grid(row=0, column=0, sticky="w")

        self.date_meta_badge = tk.Label(
            date_copy,
            textvariable=self.date_meta_var,
            bg=self.colors["navy_mist"],
            fg=self.colors["navy"],
            font=(self.fonts["heading"], 8, "bold"),
            padx=9,
            pady=4,
        )
        self.date_meta_badge.grid(row=0, column=1, sticky="e", padx=(12, 0))

        tk.Label(
            date_copy,
            textvariable=self.date_lead_var,
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            anchor="w",
            justify="left",
            wraplength=200,
            font=(self.fonts["body"], 8),
        ).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        self.calendar_btn = tk.Button(
            self.date_shell,
            text="展开日历",
            command=self._open_calendar,
            relief="flat",
            bd=0,
            cursor="hand2",
            bg=self.colors["navy_mist"],
            fg=self.colors["navy"],
            activebackground="#cadcee",
            activeforeground=self.colors["navy"],
            font=(self.fonts["body"], 10, "bold"),
            padx=16,
            pady=9,
        )
        self.calendar_btn.grid(row=0, column=1, rowspan=2, sticky="e", padx=(14, 0))

        for widget in (self.date_shell, date_copy, self.date_value_label, self.date_meta_badge):
            widget.bind("<Button-1>", self._open_calendar)

        self.calendar_panel = DatePickerPanel(
            self,
            colors=self.colors,
            fonts=self.fonts,
            on_select=self._select_date,
            on_close=self._on_calendar_closed,
        )
        self.calendar_panel.set_anchor(self.date_shell)

    def _build_switches(self, parent: tk.Widget) -> None:
        rows = [
            (
                "LLM 解释润色",
                "对最终解释进行语言整理，使输出更接近投研分析口吻。",
                self.use_llm_expl_var,
            ),
            (
                "实时文本修正",
                "当历史缓存不足时，实时调用文本修正模块辅助价格判断。",
                self.use_live_refiner_var,
            ),
            (
                "在线资讯层",
                "补充个股与行业窗口资讯，用于增强事件侧解释链。",
                self.use_online_info_var,
            ),
        ]
        for idx, (title, desc, variable) in enumerate(rows):
            toggle = ToggleSwitch(
                parent,
                title=title,
                description=desc,
                variable=variable,
                colors=self.colors,
                fonts=self.fonts,
            )
            toggle.pack(fill="x", pady=(0, 10 if idx < len(rows) - 1 else 0))
            self.toggle_rows.append(toggle)

    def _build_result_area(self) -> None:
        self.result_scroller = ScrollableFrame(self.result_host, bg=self.colors["bg"])
        self.result_scroller.grid(row=0, column=0, sticky="nsew")
        result = self.result_scroller.inner
        result.columnconfigure(0, weight=1)

        self.hero_outer, self.hero_body = self._panel(result, tone="navy", pad=22)
        self.hero_outer.pack(fill="x", pady=(0, 14))
        self._build_hero_card(self.hero_body)

        self.prob_outer, self.prob_body = self._panel(result, tone="surface", pad=18)
        self.prob_outer.pack(fill="x", pady=(0, 14))
        self._panel_title(
            self.prob_body,
            "概率分布",
            "同时看三分类强弱，而不是只盯住最终方向标签。",
        )
        self._build_probability_section(self.prob_body)

        self.committee_outer, self.committee_body = self._panel(result, tone="surface", pad=18)
        self.committee_outer.pack(fill="x", pady=(0, 14))
        self._panel_title(
            self.committee_body,
            "模型投票与集成结果",
            "展示子模型观点、权重结构，以及从 B8 到 B14 再到 C4 的决策路径。",
        )
        self.committee_content = tk.Frame(self.committee_body, bg=self.committee_body["bg"])
        self.committee_content.pack(fill="x")

        context_row = tk.Frame(result, bg=self.colors["bg"])
        context_row.pack(fill="x", pady=(0, 14))
        context_row.columnconfigure(0, weight=1)
        context_row.columnconfigure(1, weight=1)

        self.industry_outer, self.industry_body = self._panel(context_row, tone="surface_alt", pad=18)
        self.industry_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        self._panel_title(
            self.industry_body,
            "行业快照",
            "在当前 100 只样本股内部，对同组行业相对强弱做横向比较。",
        )
        self.industry_content = tk.Frame(self.industry_body, bg=self.industry_body["bg"])
        self.industry_content.pack(fill="x")

        self.online_outer, self.online_body = self._panel(context_row, tone="surface_alt", pad=18)
        self.online_outer.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        self._panel_title(
            self.online_body,
            "资讯参考",
            "高相关资讯与窗口新闻分开展示，仅作补充参考，不直接并入主判断摘要。",
        )
        self.online_content = tk.Frame(self.online_body, bg=self.online_body["bg"])
        self.online_content.pack(fill="x")

        self.explain_outer, self.explain_body = self._panel(result, tone="surface", pad=18)
        self.explain_outer.pack(fill="x", pady=(0, 14))
        self._panel_title(
            self.explain_body,
            "解释摘要",
            "从事件、价格与行业三条主线整合出最终解释，资讯另列展示。",
        )
        self.explain_content = tk.Frame(self.explain_body, bg=self.explain_body["bg"])
        self.explain_content.pack(fill="x")

        self.risk_outer, self.risk_body = self._panel(result, tone="surface_alt", pad=18)
        self.risk_outer.pack(fill="x", pady=(0, 14))
        self._panel_title(
            self.risk_body,
            "风险提示与模型边界",
            "在展示结论的同时明确不确定性与适用范围，增强系统可信度。",
        )
        self.risk_content = tk.Frame(self.risk_body, bg=self.risk_body["bg"])
        self.risk_content.pack(fill="x")

        self.detail_outer, self.detail_body = self._panel(result, tone="surface", pad=18)
        self.detail_outer.pack(fill="both", expand=True)
        self._panel_title(
            self.detail_body,
            "详细文本报告",
            "保留完整文本版输出，便于对照结构化界面与原始说明。",
        )
        text_wrap = tk.Frame(
            self.detail_body,
            bg=self.colors["surface_soft"],
            highlightthickness=1,
            highlightbackground=self.colors["line_soft"],
        )
        text_wrap.pack(fill="both", expand=True)
        text_wrap.columnconfigure(0, weight=1)
        text_wrap.rowconfigure(0, weight=1)
        self.detail_text = ScrolledText(
            text_wrap,
            wrap=tk.WORD,
            relief="flat",
            bd=0,
            bg=self.colors["surface_soft"],
            fg=self.colors["ink"],
            insertbackground=self.colors["ink"],
            font=(self.fonts["body"], 10),
            padx=18,
            pady=16,
            height=12,
        )
        self.detail_text.grid(row=0, column=0, sticky="nsew")
        self.detail_text.configure(state=tk.DISABLED)

    def _build_hero_card(self, parent: tk.Widget) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=0)

        left = tk.Frame(parent, bg=self.colors["navy"])
        left.grid(row=0, column=0, sticky="nsew")

        self.hero_kicker = tk.Label(
            left,
            textvariable=self.hero_kicker_var,
            bg=self.colors["navy"],
            fg="#d6c29b",
            font=(self.fonts["heading"], 10, "bold"),
            anchor="w",
        )
        self.hero_kicker.pack(anchor="w")

        hero_row = tk.Frame(left, bg=self.colors["navy"])
        hero_row.pack(fill="x", pady=(8, 6))
        hero_row.columnconfigure(1, weight=1)

        self.hero_badge = tk.Label(
            hero_row,
            text="等待",
            bg="#2a3f60",
            fg="#f8f3e9",
            font=(self.fonts["heading"], 11, "bold"),
            padx=12,
            pady=6,
        )
        self.hero_badge.grid(row=0, column=0, sticky="w", padx=(0, 12))

        self.hero_title = tk.Label(
            hero_row,
            textvariable=self.hero_title_var,
            bg=self.colors["navy"],
            fg="#fbf8f2",
            font=(self.fonts["display"], 28, "bold"),
            anchor="w",
            justify="left",
        )
        self.hero_title.grid(row=0, column=1, sticky="w")

        self.hero_meta = tk.Label(
            left,
            textvariable=self.hero_meta_var,
            bg=self.colors["navy"],
            fg="#aebed1",
            font=(self.fonts["body"], 10),
            anchor="w",
            justify="left",
            wraplength=620,
        )
        self.hero_meta.pack(anchor="w", pady=(0, 12))

        self.hero_summary = tk.Label(
            left,
            textvariable=self.hero_summary_var,
            bg=self.colors["navy"],
            fg="#eff4fb",
            font=(self.fonts["body"], 11),
            anchor="w",
            justify="left",
            wraplength=620,
        )
        self.hero_summary.pack(anchor="w")

        stats = tk.Frame(parent, bg=self.colors["navy"])
        stats.grid(row=0, column=1, sticky="e", padx=(24, 0))
        stats.columnconfigure(0, weight=1)
        stats.columnconfigure(1, weight=1)

        self._hero_stat(stats, "决策方式", self.quick_rule_var).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        self._hero_stat(stats, "置信度", self.quick_conf_var).grid(row=1, column=0, sticky="ew", padx=(0, 6))
        self._hero_stat(stats, "边际", self.quick_margin_var).grid(row=1, column=1, sticky="ew", padx=(6, 0))
        self._hero_stat(stats, "不确定性", self.quick_entropy_var).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))

    def _hero_stat(self, parent: tk.Widget, title: str, value_var: tk.StringVar) -> tk.Frame:
        frame = tk.Frame(parent, bg="#1e3554", padx=12, pady=10)
        tk.Label(
            frame,
            text=title,
            bg=frame["bg"],
            fg="#9fb2c8",
            font=(self.fonts["body"], 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            frame,
            textvariable=value_var,
            bg=frame["bg"],
            fg="#f8f4ec",
            font=(self.fonts["heading"], 10, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(6, 0))
        return frame

    def _build_probability_section(self, parent: tk.Widget) -> None:
        tk.Label(
            parent,
            textvariable=self.prob_lead_var,
            bg=parent["bg"],
            fg=self.colors["muted"],
            font=(self.fonts["body"], 9),
            anchor="w",
            justify="left",
        ).pack(fill="x", pady=(0, 14))

        self.prob_rows: dict[str, dict[str, object]] = {}
        config = [
            ("down", "下跌", "Down.Horizontal.TProgressbar", "价格走弱或风险释放"),
            ("neutral", "中性", "Neutral.Horizontal.TProgressbar", "方向边际有限，偏震荡"),
            ("up", "上涨", "Up.Horizontal.TProgressbar", "价格走强或催化占优"),
        ]
        for key, label, style_name, desc in config:
            row = tk.Frame(parent, bg=parent["bg"])
            row.pack(fill="x", pady=6)
            row.columnconfigure(0, weight=1)

            header = tk.Frame(row, bg=parent["bg"])
            header.grid(row=0, column=0, sticky="ew")
            header.columnconfigure(0, weight=1)
            tk.Label(
                header,
                text=label,
                bg=parent["bg"],
                fg=self.colors["ink"],
                font=(self.fonts["heading"], 11, "bold"),
            ).grid(row=0, column=0, sticky="w")
            value = tk.Label(
                header,
                text="-",
                bg=parent["bg"],
                fg=self.colors["ink_soft"],
                font=(self.fonts["heading"], 11, "bold"),
            )
            value.grid(row=0, column=1, sticky="e")

            tk.Label(
                row,
                text=desc,
                bg=parent["bg"],
                fg=self.colors["muted"],
                font=(self.fonts["body"], 8),
                anchor="w",
            ).grid(row=1, column=0, sticky="w", pady=(2, 5))

            progress = ttk.Progressbar(row, style=style_name, mode="determinate", maximum=100.0)
            progress.grid(row=2, column=0, sticky="ew")
            self.prob_rows[key] = {"value": value, "progress": progress}

    def _panel(self, parent: tk.Widget, *, tone: str = "surface", pad: int = 18) -> tuple[tk.Frame, tk.Frame]:
        bg_map = {
            "surface": self.colors["surface"],
            "surface_alt": self.colors["surface_alt"],
            "surface_soft": self.colors["surface_soft"],
            "navy": self.colors["navy"],
        }
        surface = bg_map[tone]
        outer = tk.Frame(parent, bg=self.colors["line"], bd=0, highlightthickness=0)
        inner = tk.Frame(outer, bg=surface, padx=pad, pady=pad)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        return outer, inner

    def _panel_title(self, parent: tk.Widget, title: str, subtitle: str) -> None:
        tk.Label(
            parent,
            text=title,
            bg=parent["bg"],
            fg=self.colors["ink"],
            anchor="w",
            font=(self.fonts["heading"], 14, "bold"),
        ).pack(fill="x")
        tk.Label(
            parent,
            text=subtitle,
            bg=parent["bg"],
            fg=self.colors["muted"],
            anchor="w",
            justify="left",
            wraplength=700,
            font=(self.fonts["body"], 9),
        ).pack(fill="x", pady=(4, 14))

    def _field_block(self, parent: tk.Widget, title: str, helper: str) -> None:
        tk.Label(
            parent,
            text=title,
            bg=parent["bg"],
            fg=self.colors["ink_soft"],
            anchor="w",
            font=(self.fonts["body"], 9, "bold"),
        ).pack(fill="x")
        tk.Label(
            parent,
            text=helper,
            bg=parent["bg"],
            fg=self.colors["muted"],
            anchor="w",
            justify="left",
            wraplength=280,
            font=(self.fonts["body"], 8),
        ).pack(fill="x", pady=(4, 0))

    def _clear_frame(self, frame: tk.Widget) -> None:
        for child in frame.winfo_children():
            child.destroy()

    def _on_root_configure(self, event: tk.Event) -> None:
        del event
        if self.calendar_panel.visible:
            self.calendar_panel.set_anchor(self.date_shell)

    def _normalize_stock_text(self, text: str) -> str:
        normalized = (
            text.replace("|", " ")
            .replace("｜", " ")
            .replace("_", " ")
            .replace("-", " ")
            .strip()
            .lower()
        )
        return " ".join(normalized.split())

    def _stock_matches(self, query: str) -> list[str]:
        needle = self._normalize_stock_text(query)
        if not needle:
            return list(self.stock_display_values)
        if query.strip() in self.stock_display_to_id:
            return [query.strip()]
        return [
            display
            for display in self.stock_display_values
            if needle in self.stock_search_index.get(display, self._normalize_stock_text(display))
        ]

    def _resolve_stock_display(self, raw_value: str) -> str:
        value = raw_value.strip()
        if not value:
            return ""
        if value in self.stock_display_to_id:
            return value
        matches = self._stock_matches(value)
        if len(matches) == 1:
            return matches[0]
        return ""

    def _post_stock_dropdown(self) -> None:
        try:
            self.tk.eval(f"ttk::combobox::Post {self.stock_combo}")
        except tk.TclError:
            return

    def _on_stock_search(self, event: tk.Event) -> None:
        if event.keysym in {"Up", "Down", "Left", "Right", "Return", "Escape", "Tab"}:
            return
        current_value = self.stock_var.get().strip()
        if current_value in self.stock_display_to_id:
            self.stock_combo["values"] = self.stock_display_values
            self.stock_hint_var.set("已锁定当前研究对象，可继续选择交易日或直接生成结果。")
            return
        matches = self._stock_matches(self.stock_var.get())
        self.stock_combo["values"] = matches if matches else self.stock_display_values
        if not current_value:
            self.stock_hint_var.set(f"已加载 {len(self.stock_display_values)} 只样本股，可输入代码、名称或行业快速筛选。")
        elif matches:
            self.stock_hint_var.set(f"当前匹配 {len(matches)} 只样本股，可继续输入或直接选择。")
            self.after_idle(self._post_stock_dropdown)
        else:
            self.stock_hint_var.set("未找到匹配股票，请尝试输入代码、简称或行业关键词。")

    def _select_stock_display(self, display: str) -> None:
        self.stock_var.set(display)
        self.stock_combo["values"] = self.stock_display_values
        self.stock_hint_var.set("已锁定当前研究对象，可继续选择交易日或直接生成结果。")
        self._on_stock_changed()

    def _on_stock_selected(self, event: object | None = None) -> None:
        del event
        resolved = self._resolve_stock_display(self.stock_var.get())
        if resolved:
            self._select_stock_display(resolved)

    def _commit_stock_search(self, event: tk.Event | None = None) -> None:
        del event
        if str(self.stock_combo["state"]) == str(tk.DISABLED):
            return
        resolved = self._resolve_stock_display(self.stock_var.get())
        if resolved:
            self._select_stock_display(resolved)
        elif self.stock_var.get().strip():
            self.stock_hint_var.set("当前输入仍未唯一定位到股票，请从下拉候选中选择。")

    def _on_calendar_closed(self) -> None:
        if str(self.calendar_btn["state"]) != str(tk.DISABLED):
            self.calendar_btn.configure(text="展开日历")

    def _close_calendar(self) -> None:
        self.calendar_panel.close()

    def _update_date_panel(self) -> None:
        stock_id = self._selected_stock_id()
        dates = self.stock_dates.get(stock_id, [])
        flags = self.stock_date_flags.get(stock_id, {})
        text_count = sum(1 for has_text in flags.values() if has_text)
        current_date = self.date_var.get().strip()
        has_current = bool(current_date and flags.get(current_date, False))

        if not stock_id:
            self.date_display_var.set("请选择股票后再选择日期")
            self.date_lead_var.set("先在上方确定研究对象，再打开日历查看该股票的样本日期。")
            self.date_meta_var.set("未选择股票")
            self.date_meta_badge.configure(bg=self.colors["navy_mist"], fg=self.colors["navy"])
            self.date_value_label.configure(fg=self.colors["muted"])
            self.calendar_btn.configure(state=tk.DISABLED, cursor="arrow", text="展开日历")
            self._close_calendar()
            return

        if not dates:
            self.date_display_var.set("当前股票暂无样本日期")
            self.date_lead_var.set("该股票在当前样本中没有可回放日期。")
            self.date_meta_var.set("无样本")
            self.date_meta_badge.configure(bg=self.colors["amber_soft"], fg=self.colors["amber"])
            self.date_value_label.configure(fg=self.colors["muted"])
            self.calendar_btn.configure(state=tk.DISABLED, cursor="arrow", text="展开日历")
            self._close_calendar()
            return

        if current_date:
            self.date_display_var.set(current_date)
            self.date_value_label.configure(fg=self.colors["ink"])
        else:
            self.date_display_var.set("请选择交易日")
            self.date_value_label.configure(fg=self.colors["muted"])
        self.calendar_btn.configure(
            state=tk.NORMAL if str(self.action_btn["state"]) != str(tk.DISABLED) else tk.DISABLED,
            cursor="hand2" if str(self.action_btn["state"]) != str(tk.DISABLED) else "arrow",
            text="收起日历" if self.calendar_panel.visible else "展开日历",
        )
        self.date_lead_var.set(f"样本内共 {len(dates)} 个交易日，其中 {text_count} 个带文本公告。金点为公告日期。")
        self.calendar_panel.update_context(
            self.stock_var.get() or stock_id,
            current_date,
            flags,
        )
        self.calendar_panel.set_anchor(self.date_shell)
        if has_current:
            self.date_meta_var.set("文本公告日")
            self.date_meta_badge.configure(bg=self.colors["gold_soft"], fg=self.colors["gold"])
        elif current_date:
            self.date_meta_var.set("常规交易日")
            self.date_meta_badge.configure(bg=self.colors["navy_mist"], fg=self.colors["navy"])
        else:
            self.date_meta_var.set("待选择")
            self.date_meta_badge.configure(bg=self.colors["surface_soft"], fg=self.colors["muted"])

    def _select_date(self, date_str: str) -> None:
        self.date_var.set(date_str)
        self._update_date_panel()
        self._close_calendar()

    def _open_calendar(self, event: tk.Event | None = None) -> None:
        del event
        if self.predictor is None or str(self.calendar_btn["state"]) == str(tk.DISABLED):
            return
        self._commit_stock_search()
        stock_id = self._selected_stock_id()
        if not stock_id:
            messagebox.showinfo("选择股票", "请先确定股票，再打开日历。")
            return
        available_dates = self.stock_date_flags.get(stock_id, {})
        if not available_dates:
            messagebox.showinfo("无可选日期", "当前股票在样本内没有可用交易日。")
            return
        self.calendar_panel.update_context(
            self.stock_var.get() or stock_id,
            self.date_var.get().strip(),
            available_dates,
        )
        if self.calendar_panel.visible:
            self._close_calendar()
        else:
            self.calendar_panel.open()
            self.calendar_btn.configure(text="收起日历")

    def _set_controls_enabled(self, enabled: bool) -> None:
        combo_state = "normal" if enabled else "disabled"
        btn_state = tk.NORMAL if enabled else tk.DISABLED
        self.stock_combo.configure(state=combo_state)
        self.action_btn.configure(state=btn_state)
        self.calendar_btn.configure(
            state=btn_state,
            cursor="hand2" if enabled else "arrow",
            bg=self.colors["navy_mist"] if enabled else self.colors["surface_soft"],
            fg=self.colors["navy"] if enabled else self.colors["muted"],
            activebackground="#cadcee" if enabled else self.colors["surface_soft"],
            activeforeground=self.colors["navy"] if enabled else self.colors["muted"],
        )
        for toggle in self.toggle_rows:
            toggle.set_enabled(enabled)
        if not enabled:
            self._close_calendar()
        self._update_date_panel()

    def _set_status(self, state: str, text: str) -> None:
        palette = {
            "busy": ("#23435e", "#f8f3e9"),
            "ready": (self.colors["navy_mist"], self.colors["navy"]),
            "success": (self.colors["green_soft"], self.colors["green"]),
            "error": (self.colors["red_soft"], self.colors["red"]),
        }
        bg, fg = palette.get(state, ("#23435e", "#f8f3e9"))
        self.status_var.set(text)
        self.status_badge.configure(bg=bg, fg=fg)
        if state == "busy":
            self.activity.start(10)
            self.action_btn.configure(text="分析进行中...", bg=self.colors["teal"], activebackground="#21575d")
        else:
            self.activity.stop()
            self.action_btn.configure(text="生成预测与解释", bg=self.colors["gold"], activebackground="#9c7236")

    def _resolve_tone(self, label: str) -> str:
        return label if label in {"up", "down", "neutral"} else "idle"

    def _tone_colors(self, tone: str) -> tuple[str, str]:
        palette = {
            "up": (self.colors["green_soft"], self.colors["green"]),
            "down": (self.colors["red_soft"], self.colors["red"]),
            "neutral": (self.colors["amber_soft"], self.colors["amber"]),
            "idle": (self.colors["navy_mist"], self.colors["navy"]),
            "busy": (self.colors["teal_soft"], self.colors["teal"]),
        }
        return palette.get(tone, palette["idle"])

    def _set_hero_tone(self, label_text: str, tone: str) -> None:
        bg, fg = self._tone_colors(tone)
        self.hero_badge.configure(text=label_text, bg=bg, fg=fg)

    def _set_detail_text(self, text: str) -> None:
        self.detail_text.configure(state=tk.NORMAL)
        self.detail_text.delete("1.0", tk.END)
        self.detail_text.insert("1.0", text)
        self.detail_text.configure(state=tk.DISABLED)

    def _set_placeholder(self, frame: tk.Widget, text: str) -> None:
        self._clear_frame(frame)
        tk.Label(
            frame,
            text=text,
            bg=frame["bg"],
            fg=self.colors["muted"],
            justify="left",
            wraplength=780,
            font=(self.fonts["body"], 10),
            anchor="w",
        ).pack(fill="x")

    def _render_idle_state(self, kicker: str, title: str, meta: str, summary: str) -> None:
        self.hero_kicker_var.set(kicker)
        self.hero_title_var.set(title)
        self.hero_meta_var.set(meta)
        self.hero_summary_var.set(summary)
        self.quick_rule_var.set("规则 -")
        self.quick_conf_var.set("置信度 -")
        self.quick_margin_var.set("边际 -")
        self.quick_entropy_var.set("熵 -")
        self.prob_lead_var.set("生成结果后，这里会展示下跌 / 中性 / 上涨三类概率的相对强弱。")
        self._set_hero_tone("待分析", "idle")

        for key in ("down", "neutral", "up"):
            row = self.prob_rows[key]
            row["value"].configure(text="-")
            row["progress"].configure(value=0.0)

        self._set_placeholder(self.committee_content, "结果生成后，这里会展示子模型投票结构与 B8 / B14 / C4 的集成路径。")
        self._set_placeholder(self.industry_content, "行业快照会在成功预测后显示，包括行业组、样本数量和横向强弱。")
        self._set_placeholder(self.online_content, "资讯参考模块会把高相关资讯和窗口新闻分开展示；若关闭或无数据，会在这里优雅降级。")
        self._set_placeholder(self.explain_content, "最终解释会聚焦价格、事件与行业三条主线；资讯参考会单独放在旁侧模块。")
        self._set_placeholder(self.risk_content, "风险提示与模型边界会在结果生成后显示，用于说明不确定性、样本限制和非投资建议属性。")
        self._set_detail_text("详细文本报告会在结果生成后显示。")
        self.result_scroller.scroll_to_top()

    def _human_rule(self, rule: str) -> str:
        mapping = {
            "argmax": "按最高概率直接判定",
            "threshold_override_up": "阈值规则上修为上涨",
            "threshold_override_down": "阈值规则下修为下跌",
        }
        return mapping.get(rule, rule or "-")

    def _human_bias(self, value: str) -> str:
        mapping = {
            "strong": "行业偏强",
            "mild": "行业偏暖",
            "neutral": "行业分化",
            "weak": "行业偏弱",
            "very_weak": "行业明显承压",
            "sample_small": "样本不足",
            "positive": "偏利多",
            "negative": "偏利空",
            "mixed": "多空交织",
            "none": "暂无有效信号",
        }
        return mapping.get(value, value or "-")

    def _list_with_bullets(self, parent: tk.Widget, items: list[str], accent: str, wraplength: int) -> None:
        if not items:
            tk.Label(
                parent,
                text="暂无可展示内容。",
                bg=parent["bg"],
                fg=self.colors["muted"],
                justify="left",
                wraplength=wraplength,
                font=(self.fonts["body"], 9),
            ).pack(fill="x")
            return
        for item in items:
            row = tk.Frame(parent, bg=parent["bg"])
            row.pack(fill="x", pady=4)
            dot = tk.Frame(row, bg=accent, width=6, height=6)
            dot.pack(side="left", anchor="n", pady=(7, 0))
            dot.pack_propagate(False)
            tk.Label(
                row,
                text=item,
                bg=parent["bg"],
                fg=self.colors["ink_soft"],
                justify="left",
                wraplength=wraplength,
                font=(self.fonts["body"], 9),
                anchor="w",
            ).pack(side="left", fill="x", expand=True, padx=(10, 0))

    def _news_relevance_badge(self, level: str) -> tuple[str, str, str]:
        mapping = {
            "high": ("高相关", self.colors["green_soft"], self.colors["green"]),
            "medium": ("中相关", self.colors["gold_soft"], self.colors["amber"]),
            "low": ("参考", self.colors["navy_mist"], self.colors["navy"]),
        }
        return mapping.get(level, ("参考", self.colors["surface_soft"], self.colors["muted"]))

    def _render_news_section(
        self,
        parent: tk.Widget,
        *,
        title: str,
        items: list[dict],
        empty_text: str,
        accent: str,
        wraplength: int,
        show_rank: bool = False,
        render_header: bool = True,
    ) -> None:
        if render_header:
            tk.Label(
                parent,
                text=title,
                bg=parent["bg"],
                fg=self.colors["muted"],
                font=(self.fonts["body"], 8, "bold"),
                anchor="w",
            ).pack(fill="x", pady=(12, 6))
        if not items:
            self._list_with_bullets(parent, [empty_text], accent, wraplength)
            return
        for idx, item in enumerate(items, start=1):
            outer, body = self._panel(parent, tone="surface_soft", pad=12)
            outer.pack(fill="x", pady=(0, 8))

            top = tk.Frame(body, bg=body["bg"])
            top.pack(fill="x")
            if show_rank:
                tk.Label(
                    top,
                    text=str(idx),
                    bg=self.colors["navy"],
                    fg="#ffffff",
                    font=(self.fonts["heading"], 9, "bold"),
                    padx=7,
                    pady=3,
                ).pack(side="left")
            meta = " | ".join(
                part for part in [str(item.get("date", "")).strip(), str(item.get("source", "")).strip()] if part
            ) or "窗口资讯"
            tk.Label(
                top,
                text=meta,
                bg=body["bg"],
                fg=self.colors["muted"],
                font=(self.fonts["body"], 8),
                anchor="w",
            ).pack(side="left", padx=(8 if show_rank else 0, 0))

            badge_text, badge_bg, badge_fg = self._news_relevance_badge(str(item.get("relevance_label", "low")))
            tk.Label(
                top,
                text=badge_text,
                bg=badge_bg,
                fg=badge_fg,
                font=(self.fonts["body"], 8, "bold"),
                padx=8,
                pady=3,
            ).pack(side="right")

            tk.Label(
                body,
                text=str(item.get("title", "")).strip() or "暂无标题",
                bg=body["bg"],
                fg=self.colors["ink"],
                justify="left",
                wraplength=wraplength,
                font=(self.fonts["heading"], 10, "bold"),
                anchor="w",
            ).pack(fill="x", pady=(8, 0))

    def _render_collapsible_news_section(
        self,
        parent: tk.Widget,
        *,
        title: str,
        items: list[dict],
        empty_text: str,
        accent: str,
        wraplength: int,
        state_attr: str,
    ) -> None:
        if not items:
            self._render_news_section(
                parent,
                title=title,
                items=[],
                empty_text=empty_text,
                accent=accent,
                wraplength=wraplength,
            )
            return

        header = tk.Frame(parent, bg=parent["bg"])
        header.pack(fill="x", pady=(12, 6))
        header.columnconfigure(0, weight=1)

        tk.Label(
            header,
            text=title,
            bg=parent["bg"],
            fg=self.colors["muted"],
            font=(self.fonts["body"], 8, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        count_badge = tk.Label(
            header,
            text=f"{len(items)} 条",
            bg=self.colors["surface_soft"],
            fg=self.colors["ink_soft"],
            font=(self.fonts["body"], 8, "bold"),
            padx=8,
            pady=3,
        )
        count_badge.grid(row=0, column=1, sticky="e", padx=(8, 8))

        body = tk.Frame(parent, bg=parent["bg"])
        self._render_news_section(
            body,
            title="",
            items=items,
            empty_text=empty_text,
            accent=accent,
            wraplength=wraplength,
            render_header=False,
        )

        def sync() -> None:
            expanded = bool(getattr(self, state_attr))
            if expanded:
                body.pack(fill="x")
                toggle_btn.configure(text="收起")
            else:
                body.pack_forget()
                toggle_btn.configure(text="展开")

        def toggle() -> None:
            setattr(self, state_attr, not bool(getattr(self, state_attr)))
            sync()

        toggle_btn = tk.Button(
            header,
            text="展开",
            command=toggle,
            relief="flat",
            bd=0,
            cursor="hand2",
            bg=self.colors["navy_mist"],
            fg=self.colors["navy"],
            activebackground="#cadcee",
            activeforeground=self.colors["navy"],
            font=(self.fonts["body"], 8, "bold"),
            padx=10,
            pady=4,
        )
        toggle_btn.grid(row=0, column=2, sticky="e")
        sync()

    def _render_committee(self, result: dict) -> None:
        self._clear_frame(self.committee_content)
        committee = result["committee"]
        pipeline = result["pipeline"]

        member_grid = tk.Frame(self.committee_content, bg=self.committee_content["bg"])
        member_grid.pack(fill="x")
        for col in range(3):
            member_grid.columnconfigure(col, weight=1)

        for idx, member in enumerate(committee["members"]):
            outer, body = self._panel(member_grid, tone="surface_soft", pad=14)
            outer.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0 if idx == 2 else 6))

            tone = self._resolve_tone(member["label"])
            badge_bg, badge_fg = self._tone_colors(tone)

            header = tk.Frame(body, bg=body["bg"])
            header.pack(fill="x")
            tk.Label(
                header,
                text=member["alias"].upper(),
                bg=body["bg"],
                fg=self.colors["navy"],
                font=(self.fonts["heading"], 11, "bold"),
            ).pack(side="left")
            tk.Label(
                header,
                text=member["label_cn"],
                bg=badge_bg,
                fg=badge_fg,
                font=(self.fonts["body"], 9, "bold"),
                padx=10,
                pady=5,
            ).pack(side="right")

            tk.Label(
                body,
                text=f"权重 {member['weight']:.2f}",
                bg=body["bg"],
                fg=self.colors["muted"],
                font=(self.fonts["body"], 8),
            ).pack(anchor="w", pady=(10, 8))

            probs = member["probabilities"]
            for line in [
                f"下跌 {probs['down']:.2%}",
                f"中性 {probs['neutral']:.2%}",
                f"上涨 {probs['up']:.2%}",
            ]:
                tk.Label(
                    body,
                    text=line,
                    bg=body["bg"],
                    fg=self.colors["ink_soft"],
                    font=(self.fonts["body"], 9),
                    anchor="w",
                ).pack(fill="x", pady=1)

        pipeline_wrap = tk.Frame(self.committee_content, bg=self.committee_content["bg"])
        pipeline_wrap.pack(fill="x", pady=(14, 0))
        for col in range(3):
            pipeline_wrap.columnconfigure(col, weight=1)

        stages = [
            ("B8 集成", pipeline["b8_ensemble"]["argmax_label_cn"], self._resolve_tone(pipeline["b8_ensemble"]["argmax_label"])),
            ("B14 阈值层", pipeline["b14_threshold"]["decision_label_cn"], self._resolve_tone(pipeline["b14_threshold"]["decision_label"])),
            ("C4 最终层", pipeline["c4_final_threshold"]["decision_label_cn"], self._resolve_tone(pipeline["c4_final_threshold"]["decision_label"])),
        ]
        for idx, (name, value, tone) in enumerate(stages):
            outer, body = self._panel(pipeline_wrap, tone="surface_alt", pad=14)
            outer.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0 if idx == 2 else 6))
            badge_bg, badge_fg = self._tone_colors(tone)
            tk.Label(
                body,
                text=name,
                bg=body["bg"],
                fg=self.colors["muted"],
                font=(self.fonts["body"], 8, "bold"),
                anchor="w",
            ).pack(fill="x")
            tk.Label(
                body,
                text=value,
                bg=badge_bg,
                fg=badge_fg,
                font=(self.fonts["heading"], 10, "bold"),
                padx=10,
                pady=6,
            ).pack(anchor="w", pady=(8, 0))

    def _render_industry(self, result: dict) -> None:
        self._clear_frame(self.industry_content)
        industry = result.get("industry_context", {})
        if not industry.get("industry_group"):
            self._set_placeholder(self.industry_content, "当前样本没有可用行业分组信息，无法给出横向行业快照。")
            return

        tk.Label(
            self.industry_content,
            text=f"{industry['industry_group']} | {self._human_bias(str(industry.get('bias', 'neutral')))}",
            bg=self.industry_content["bg"],
            fg=self.colors["ink"],
            font=(self.fonts["heading"], 12, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            self.industry_content,
            text=(
                f"同行样本 {industry.get('peer_count', 0)} 只，"
                f"近 5 日均值 {float(industry.get('peer_ret_5_mean', 0.0)):.2%}，"
                f"正收益占比 {float(industry.get('peer_positive_ratio', 0.0)):.0%}。"
            ),
            bg=self.industry_content["bg"],
            fg=self.colors["ink_soft"],
            font=(self.fonts["body"], 9),
            anchor="w",
            justify="left",
            wraplength=350,
        ).pack(fill="x", pady=(10, 6))

        metrics = [
            f"目标股在行业内 5 日收益分位约 {float(industry.get('target_ret_5_rank_pct', 0.0)):.0%}",
            f"目标股在行业内 10 日均线偏离分位约 {float(industry.get('target_ma10_gap_rank_pct', 0.0)):.0%}",
        ]
        self._list_with_bullets(self.industry_content, metrics, self.colors["gold"], 340)

    def _render_online_info(self, result: dict) -> None:
        self._clear_frame(self.online_content)
        self.reference_news_expanded = False
        online = result.get("online_info", {})
        if not online.get("enabled"):
            message = online.get("error") or "当前未启用在线资讯层，结果解释仅基于价格、文本与行业快照。"
            self._set_placeholder(self.online_content, message)
            return

        stock_bucket = online.get("stock_news", {})
        industry_bucket = online.get("industry_news", {})
        reference_items = list(stock_bucket.get("reference_items", []))
        summary = (
            f"高相关个股 {stock_bucket.get('count', 0)} 条，行业 {industry_bucket.get('count', 0)} 条，"
            f"窗口参考 {stock_bucket.get('reference_count', len(reference_items))} 条，"
            f"provider 为 {online.get('provider', '-')}"
        )
        tk.Label(
            self.online_content,
            text=summary,
            bg=self.online_content["bg"],
            fg=self.colors["ink"],
            font=(self.fonts["heading"], 11, "bold"),
            anchor="w",
        ).pack(fill="x")

        bias_line = (
            f"高相关个股资讯语义 {self._human_bias(str(stock_bucket.get('bias', 'none')))}，"
            f"行业资讯语义 {self._human_bias(str(industry_bucket.get('bias', 'none')))}。"
            " 主判断只参考高相关资讯；窗口新闻参考仅用于补充浏览。"
        )
        tk.Label(
            self.online_content,
            text=bias_line,
            bg=self.online_content["bg"],
            fg=self.colors["ink_soft"],
            font=(self.fonts["body"], 9),
            anchor="w",
            justify="left",
            wraplength=350,
        ).pack(fill="x", pady=(10, 6))

        themes = []
        if stock_bucket.get("top_themes"):
            themes.append("高相关个股主线：" + "、".join(stock_bucket.get("top_themes", [])))
        if industry_bucket.get("top_themes"):
            themes.append("行业主线：" + "、".join(industry_bucket.get("top_themes", [])))
        if themes:
            self._list_with_bullets(self.online_content, themes, self.colors["teal"], 340)
        if (
            int(stock_bucket.get("count", 0)) <= 0
            and int(industry_bucket.get("count", 0)) <= 0
            and not reference_items
            and not themes
        ):
            self._set_placeholder(self.online_content, "窗口期内没有筛出可展示的高相关资讯或参考新闻。")
            return

        self._render_news_section(
            self.online_content,
            title="高相关个股资讯",
            items=list(stock_bucket.get("items", []))[:3],
            empty_text="窗口内没有筛出直接提到当前股票的高相关标题。",
            accent=self.colors["teal"],
            wraplength=316,
            show_rank=True,
        )
        self._render_news_section(
            self.online_content,
            title="行业资讯",
            items=list(industry_bucket.get("items", []))[:2],
            empty_text="窗口内没有抓到可展示的行业标题。",
            accent=self.colors["gold"],
            wraplength=316,
        )
        self._render_collapsible_news_section(
            self.online_content,
            title="窗口新闻参考",
            items=reference_items[:3],
            empty_text="当前没有需要单独展示的泛市场参考新闻。",
            accent=self.colors["navy"],
            wraplength=316,
            state_attr="reference_news_expanded",
        )

    def _render_explanation(self, result: dict) -> None:
        self._clear_frame(self.explain_content)
        narrative = result["narrative"]

        highlight = tk.Frame(self.explain_content, bg=self.colors["gold_soft"], padx=16, pady=14)
        highlight.pack(fill="x", pady=(0, 14))
        tk.Label(
            highlight,
            text="解释摘要",
            bg=highlight["bg"],
            fg=self.colors["amber"],
            font=(self.fonts["body"], 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            highlight,
            text=narrative.get("summary", "暂无解释摘要。"),
            bg=highlight["bg"],
            fg=self.colors["ink"],
            justify="left",
            wraplength=860,
            font=(self.fonts["body"], 11),
            anchor="w",
        ).pack(fill="x", pady=(6, 0))

        groups = [
            ("价格依据", list(narrative.get("price_evidence", [])), self.colors["gold"]),
            ("事件与行业依据", list(narrative.get("text_evidence", [])), self.colors["navy"]),
        ]
        for title, items, accent in groups:
            outer, body = self._panel(self.explain_content, tone="surface_soft", pad=14)
            outer.pack(fill="x", pady=(0, 10))
            tk.Label(
                body,
                text=title,
                bg=body["bg"],
                fg=self.colors["ink"],
                font=(self.fonts["heading"], 11, "bold"),
                anchor="w",
            ).pack(fill="x", pady=(0, 8))
            self._list_with_bullets(body, items, accent, 820)

    def _render_risks(self, result: dict) -> None:
        self._clear_frame(self.risk_content)
        risks = list(result["narrative"].get("risks", []))
        self._list_with_bullets(self.risk_content, risks, self.colors["red"], 860)

        note = tk.Frame(self.risk_content, bg=self.colors["surface"], padx=14, pady=12)
        note.pack(fill="x", pady=(14, 0))
        tk.Label(
            note,
            text="模型边界",
            bg=note["bg"],
            fg=self.colors["red"],
            font=(self.fonts["body"], 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            note,
            text=(
                "本界面展示的是样本内解释型预测结果，用于研究、展示与教学汇报。"
                "它依赖于已有价格特征、公告文本和检索到的窗口资讯，不构成投资建议。"
            ),
            bg=note["bg"],
            fg=self.colors["ink_soft"],
            justify="left",
            wraplength=860,
            font=(self.fonts["body"], 9),
            anchor="w",
        ).pack(fill="x", pady=(6, 0))

    def _update_probabilities(self, prediction: dict) -> None:
        probs = prediction["probabilities"]
        values = {
            "down": float(probs["down"]) * 100.0,
            "neutral": float(probs["neutral"]) * 100.0,
            "up": float(probs["up"]) * 100.0,
        }
        for key, value in values.items():
            self.prob_rows[key]["value"].configure(text=f"{value:.2f}%")
            self.prob_rows[key]["progress"].configure(value=value)
        self.prob_lead_var.set(
            f"当前最大概率为 {prediction['decision_label_cn']}，领先第二高类别约 {prediction['margin'] * 100:.2f} 个百分点。"
        )

    def _render_success(self, result: dict, report: str) -> None:
        query = result["query"]
        prediction = result["prediction"]
        online = result.get("online_info", {})
        tone = self._resolve_tone(prediction["decision_label"])

        self.hero_kicker_var.set("最终判断")
        self.hero_title_var.set(prediction["decision_label_cn"])
        self.hero_meta_var.set(f"{query['stock_name']}  |  {query['stock_id']}  |  {query['trade_date']}")
        self.hero_summary_var.set(result["narrative"].get("summary", "暂无解释摘要。"))
        self.quick_rule_var.set(self._human_rule(prediction["decision_rule"]))
        self.quick_conf_var.set(f"{prediction['confidence']:.4f}")
        self.quick_margin_var.set(f"{prediction['margin']:.4f}")
        self.quick_entropy_var.set(f"{prediction['entropy']:.4f}")
        self._set_hero_tone(prediction["decision_label_cn"], tone)

        self._update_probabilities(prediction)
        self._render_committee(result)
        self._render_industry(result)
        self._render_online_info(result)
        self._render_explanation(result)
        self._render_risks(result)

        detail_header = (
            f"{query['stock_name']}({query['stock_id']}) | {query['trade_date']} | "
            f"在线资讯 个股 {online.get('stock_news', {}).get('count', 0)} 条 / "
            f"行业 {online.get('industry_news', {}).get('count', 0)} 条 / "
            f"参考 {online.get('stock_news', {}).get('reference_count', 0)} 条\n\n"
        )
        self._set_detail_text(detail_header + report)
        self.result_scroller.scroll_to_top()

    def _load_predictor_async(self) -> None:
        def worker() -> None:
            try:
                predictor = ExplainablePredictor(
                    data_path=Path(DEFAULT_DATA_PATH),
                    stock_master_path=Path(DEFAULT_STOCK_MASTER_PATH),
                    b8_dir=Path(DEFAULT_B8_DIR),
                    b14_dir=Path(DEFAULT_B14_DIR),
                    c3_dir=Path(DEFAULT_C3_DIR),
                    c4_dir=Path(DEFAULT_C4_DIR),
                    historical_llm_dir=Path(DEFAULT_A18_DIR),
                )
            except Exception:
                err = traceback.format_exc()
                self.after(0, lambda: self._load_failed(err))
                return
            self.after(0, lambda: self._load_succeeded(predictor))

        threading.Thread(target=worker, daemon=True).start()

    def _load_failed(self, err: str) -> None:
        self._set_status("error", "模型加载失败")
        self._set_controls_enabled(False)
        self._render_idle_state(
            "加载失败",
            "模型未能就绪",
            "请检查模型权重、数据路径或 Python 环境配置。",
            "界面已进入失败状态，右侧保留了详细错误信息，方便定位问题。",
        )
        self._set_hero_tone("加载失败", "down")
        self._set_detail_text(err)
        messagebox.showerror("加载失败", "模型加载失败，请检查模型文件、数据路径或运行环境。")

    def _load_succeeded(self, predictor: ExplainablePredictor) -> None:
        self.predictor = predictor
        self.stock_display_to_id.clear()
        self.stock_search_index.clear()
        values = []
        for row in predictor.available_stocks():
            display = f"{row['stock_id']} | {row['stock_name']} | {row['industry_group']}"
            values.append(display)
            self.stock_display_to_id[display] = row["stock_id"]
            meta = predictor.stock_lookup.get(row["stock_id"], {})
            search_parts = [row["stock_id"], row["stock_name"], row["industry_group"], str(meta.get("industry_keywords", ""))]
            self.stock_search_index[display] = self._normalize_stock_text(
                " ".join(part for part in [display, *search_parts] if part)
            )
        self.stock_display_values = values
        self.stock_combo["values"] = values
        self.stock_dates = {}
        self.stock_date_flags = {}
        date_df = predictor.df[["stock_id", "trade_date", "has_text"]].copy()
        date_df["trade_date"] = date_df["trade_date"].dt.strftime("%Y-%m-%d")
        date_df["has_text"] = date_df["has_text"].fillna(0).astype(int).astype(bool)
        for stock_id, group in date_df.groupby("stock_id", sort=True):
            group = group.sort_values("trade_date")
            self.stock_dates[str(stock_id)] = group["trade_date"].tolist()
            self.stock_date_flags[str(stock_id)] = {
                row.trade_date: bool(row.has_text)
                for row in group.itertuples(index=False)
            }
        self.stock_hint_var.set(f"已加载 {len(values)} 只样本股，可输入代码、名称或行业快速筛选。")
        if values:
            self.stock_var.set(values[0])
            self._on_stock_changed()
        self._set_controls_enabled(True)
        self._set_status("ready", "模型已就绪")
        self._render_idle_state(
            "系统就绪",
            "等待开始分析",
            "左侧参数配置已经可用",
            "当前链路保持不变：B3 / B4 / B7 → B8 → B14 → 文本修正 → C4。点击顶部按钮即可生成展示级结果页。",
        )

    def _selected_stock_id(self) -> str:
        resolved = self._resolve_stock_display(self.stock_var.get())
        return self.stock_display_to_id.get(resolved, "")

    def _on_stock_changed(self, event: object | None = None) -> None:
        del event
        stock_id = self._selected_stock_id()
        dates = self.stock_dates.get(stock_id, [])
        if self.stock_var.get().strip():
            resolved = self._resolve_stock_display(self.stock_var.get())
            if resolved:
                self.stock_var.set(resolved)
        if self.date_var.get() not in dates:
            self.date_var.set(dates[-1] if dates else "")
        self.stock_combo["values"] = self.stock_display_values
        self._update_date_panel()

    def _predict_async(self) -> None:
        if self.predictor is None:
            messagebox.showwarning("尚未就绪", "模型仍在加载，请稍后再试。")
            return
        self._commit_stock_search()
        stock_id = self._selected_stock_id()
        trade_date = self.date_var.get().strip()
        if not stock_id or not trade_date:
            messagebox.showwarning("参数缺失", "请选择股票和交易日期。")
            return

        self._set_controls_enabled(False)
        self._set_status("busy", "正在生成预测")
        self._render_idle_state(
            "分析中",
            "正在组合解释链",
            f"{stock_id}  |  {trade_date}",
            "系统正在依次计算价格分支、文本修正、行业快照和在线资讯，请稍候。",
        )
        self._set_hero_tone("分析中", "busy")

        def worker() -> None:
            try:
                result = self.predictor.predict(
                    stock_id=stock_id,
                    trade_date=trade_date,
                    enable_live_llm_refiner=self.use_live_refiner_var.get(),
                    enable_llm_explanation=self.use_llm_expl_var.get(),
                    enable_online_info=self.use_online_info_var.get(),
                    api_key_env="DASHSCOPE_API_KEY",
                    live_refiner_model="qwen-turbo",
                    explanation_model="qwen-plus-latest",
                    request_timeout=60.0,
                )
                save_outputs(result, DEFAULT_SAVE_DIR)
                report = render_text_report(result)
            except Exception:
                err = traceback.format_exc()
                self.after(0, lambda: self._predict_failed(err))
                return
            self.after(0, lambda: self._predict_succeeded(result, report))

        threading.Thread(target=worker, daemon=True).start()

    def _predict_failed(self, err: str) -> None:
        self._set_controls_enabled(True)
        self._set_status("error", "预测失败")
        self._render_idle_state(
            "生成失败",
            "本次结果未成功生成",
            "请检查模型文件、网络设置或在线接口环境变量。",
            "系统已经保留详细错误信息，便于在答辩前快速定位问题并修复。",
        )
        self._set_hero_tone("预测失败", "down")
        self._set_detail_text(err)
        messagebox.showerror("预测失败", "结果生成失败，请检查模型、网络接口或环境变量配置。")

    def _predict_succeeded(self, result: dict, report: str) -> None:
        self._set_controls_enabled(True)
        self._set_status("success", "预测完成")
        self.output_path_var.set(str(DEFAULT_SAVE_DIR))
        self._render_success(result, report)

    def _open_output_dir(self) -> None:
        path = self.last_output_dir
        path.mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(str(path))
        else:
            messagebox.showinfo("结果目录", str(path))


def main() -> None:
    app = ExplainableUI()
    app.mainloop()


if __name__ == "__main__":
    main()
