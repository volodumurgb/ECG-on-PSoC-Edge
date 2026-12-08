"""Board monitor GUI. Launch:  .venv/Scripts/python app.py"""
import collections
import csv
import functools
import json
import pathlib
import queue
import sys
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets as W

import engine as e

HERE = pathlib.Path(__file__).resolve().parent
LEVELS = ["INFO", "WARN", "ERROR", "RAW"]
LOG_KEEP, LOG_SHOW = 100_000, 5_000  # lines kept for filter/export, lines drawn
METRICS = {"hrv": "HRV RMSSD (ms)", "regularity": "Regularity (%)", "cycles": "Cycles / window",
           "delay": "Report delay (s of signal)", "errors": "Board errors"}
AXIS = {"hrv": "ms", "regularity": "%", "cycles": "cycles", "delay": "s", "errors": "count"}
ABOUT = {"hrv": "Beat-to-beat variability reported by the ECG firmware",
         "regularity": "Pulse regularity reported by the PPG firmware for one window",
         "cycles": "Processor cycles the board used to analyse one window",
         "delay": "Signal already sent when a beat report arrived, minus the beat time",
         "errors": "Number of ERR lines received from the board"}
# key: (colour, legend shape, legend text)
SERIES = {"signal": ("#2a78d6", "line", "Blue line = signal sent to board"),
          "reference": ("#1baf7a", "triangle", "Green triangle = reference beat (database)"),
          "board": ("#eb6834", "circle", "Orange circle = beat found by board"),
          "hr": ("#eb6834", "line", "Orange = board heart rate"),
          "hr_ref": ("#1baf7a", "dash", "Green dashed = reference heart rate"),
          "hr_low": ("#8a8a86", "circle", "Grey circle = low-confidence board heart rate"),
          "metric": ("#2a78d6", "line", "Blue (bottom) = board value")}
BADGE = {"PASS": "#1a7f37", "FAIL": "#c62828", "ABORTED": "#c62828", "WRONG FIRMWARE": "#c62828"}
HOVER_PIXELS = 12
TIP_LINGER_MS = 4000  # how long the info box stays after the mouse leaves a point
EXPLAIN = {
    None: "Load a database and start a run. Hover any line or marker for details.",
    "ecg": "ECG: \u25cf on top of \u25bc = the board found the annotated heartbeat. \u25bc alone = missed "
           "beat. \u25cf alone = extra detection. Beats near the live edge may not be reported yet. "
           "Hover for details.",
    "ppg": "PPG: \u25bc marks the heartbeat in the ECG recorded alongside (R peak). \u25cf marks the pulse "
           "peak the board found in the light signal (a dip here), normally a few tenths of a second "
           "after \u25bc, so they do not overlap. Hover for details.",
}
SIGNAL_TITLE = {"mitbih": "ECG sent to board (1024 counts = 1 mV)",
                "ptt": "PPG light intensity sent to board (raw counts, start value removed)",
                "wrist": "Wrist PPG sent to board (counts, rescaled for each record)",
                None: "Signal sent to board"}
AI_ROWS = ("N", "S", "V", "B", "rejected")  # timeline rows and matrix columns
AI_TRUTH = ("N", "S", "V", "B", "other", "unlabelled", "no beat")
AI_MARKS = {"agrees": ("#1baf7a", "o", "green circle = agrees with database"),
            "differs": ("#d03b3b", "x", "red cross = differs"),
            "not comparable": ("#8a8a86", "s", "grey square = not comparable"),
            "rejected": ("#c98500", "d", "amber diamond = rejected by quality check")}
QUALITY_BITS = {1: "flatline", 2: "saturation", 4: "signal loss", 8: "high-frequency noise",
                16: "baseline shift", 32: "step", 64: "constant samples"}
BEAT_CLASSES = {0: "N (normal)", 1: "S (supraventricular)", 2: "V (ventricular)",
                3: "B (bundle branch block)", 4: "not classified (unusable signal)"}


def button(text, slot, layout):
    b = W.QPushButton(text)
    b.clicked.connect(slot)
    layout.addWidget(b)
    return b


def labelled(text, widget, layout):
    label = W.QLabel(text)
    label.setBuddy(widget)
    layout.addWidget(label)
    layout.addWidget(widget)
    return widget


def legend_icon(colour, shape):
    pixmap = QtGui.QPixmap(24, 14)
    pixmap.fill(QtCore.Qt.transparent)
    paint = QtGui.QPainter(pixmap)
    paint.setRenderHint(QtGui.QPainter.Antialiasing)
    if shape in ("line", "dash"):
        style = QtCore.Qt.SolidLine if shape == "line" else QtCore.Qt.DotLine
        paint.setPen(QtGui.QPen(QtGui.QColor(colour), 3, style))
        paint.drawLine(1, 7, 23, 7)
    else:
        paint.setPen(QtCore.Qt.NoPen)
        paint.setBrush(QtGui.QColor(colour))
        if shape == "circle":
            paint.drawEllipse(6, 1, 12, 12)
        else:
            paint.drawPolygon(QtGui.QPolygon([QtCore.QPoint(5, 1), QtCore.QPoint(19, 1),
                                              QtCore.QPoint(12, 13)]))
    paint.end()
    return QtGui.QIcon(pixmap)


def chart_title(plot, text):
    plot.setTitle(text, size="9pt")  # pyqtgraph reserves 30 px for a title; short charts need that room
    plot.titleLabel.setMaximumHeight(18)
    plot.layout.setRowFixedHeight(0, 18)


def spin(low, high, value, decimals=0, suffix=""):
    s = W.QDoubleSpinBox()
    s.setRange(low, high)
    s.setDecimals(decimals)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


class Card(W.QFrame):
    """Current value with the session minimum and maximum."""

    def __init__(self, title):
        super().__init__()
        self.setFrameShape(W.QFrame.StyledPanel)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        self.value, self.range = W.QLabel("-"), W.QLabel(" ")
        font = self.value.font()
        font.setPointSize(15)
        font.setBold(True)
        self.value.setFont(font)
        for widget in (W.QLabel(title), self.value, self.range):
            widget.setMinimumWidth(1)  # cards share whatever width the panel is given
            layout.addWidget(widget)
        self.low = self.high = None

    def set(self, value, extremes=True):
        if value is None or not np.isfinite(value):
            self.value.setText("-")
            return
        def text(number):
            return f"{number:,.4g}" if abs(number) < 10000 else f"{number:,.0f}"

        self.value.setText(text(value))
        if extremes:
            self.low = value if self.low is None else min(self.low, value)
            self.high = value if self.high is None else max(self.high, value)
            self.range.setText(f"min {text(self.low)}  max {text(self.high)}")

    def clear(self):
        self.value.setEnabled(True)
        self.low = self.high = None
        self.value.setText("-")
        self.range.setText(" ")


class Window(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PSoC Edge board monitor")
        self.resize(1400, 900)
        self.engine = e.Engine()
        self.database, self.connected, self.state = None, False, "idle"
        self.can_flash, self.restart_after_flash = False, False
        self.logs = collections.deque(maxlen=LOG_KEEP)
        self.results, self.last_rx, self.rx_bytes = [], None, collections.deque()
        self.limits = json.loads((HERE / "thresholds.json").read_text(encoding="utf-8"))
        self.new_data(None)
        self.build()
        self.set_theme(True)
        self.timer = QtCore.QTimer(self, interval=33, timeout=self.tick)
        self.timer.start()
        self.refresh_ports()
        self.update_controls()

    # ------------------------------------------------------------ layout
    def build(self):
        root = W.QWidget()
        self.setCentralWidget(root)
        outer = W.QVBoxLayout(root)

        row = W.QHBoxLayout()
        outer.addLayout(row)
        self.port = labelled("&Port", W.QComboBox(), row)
        self.port.setMinimumWidth(230)
        button("Refresh", self.refresh_ports, row)
        self.baud = labelled("&Baud", W.QComboBox(), row)
        self.baud.addItems(["115200", "230400", "460800", "921600", "57600"])
        self.connect_button = button("Connect", self.toggle_connection, row)
        self.reset_button = button("Reset board", self.engine.reset, row)
        self.flash_button = button("Flash firmware", self.ask_flash, row)
        self.health = W.QLabel()
        self.health.setMinimumWidth(1)  # long status text must not stop the window or panels shrinking
        row.addWidget(self.health, 1)
        self.dark = W.QCheckBox("Dark theme")
        self.dark.setChecked(True)
        self.dark.toggled.connect(self.set_theme)
        row.addWidget(self.dark)

        row = W.QHBoxLayout()
        outer.addLayout(row)
        self.source = labelled("&Database", W.QComboBox(), row)
        self.source.addItem("Choose a database...", None)
        for name, path in e.PRESETS.items():
            if path.is_dir():
                self.source.addItem(name, str(path))
        self.source.activated.connect(self.choose_preset)
        button("Browse...", self.browse, row)
        self.channel = labelled("PPG c&hannel", W.QComboBox(), row)
        self.channel.addItems(e.common.CHANNELS)
        self.channel.setCurrentText("pleth_3")
        self.info = W.QLabel("No database loaded")
        self.info.setWordWrap(True)
        self.info.setMinimumWidth(1)
        row.addWidget(self.info, 1)

        row = W.QHBoxLayout()
        outer.addLayout(row)
        self.start_button = button("Start", self.start, row)
        self.pause_button = button("Pause", lambda: self.engine.pause(self.state == "running"), row)
        self.stop_button = button("Stop", self.engine.stop, row)
        self.speed = labelled("S&peed", spin(0.5, 40, 10, 1, " x"), row)
        self.seconds = labelled("Seconds per record (0 = all)", spin(0, 100000, 60), row)
        self.min_f1 = labelled("Pass if F1 >=", spin(0, 1, 0.9, 3), row)
        self.min_f1.setSingleStep(0.01)
        self.record_box = W.QCheckBox("Record session")
        row.addWidget(self.record_box)
        self.replay_button = button("Replay session...", self.replay, row)
        self.progress = W.QProgressBar()
        # the system accent colour can be red, which reads as a failure
        self.progress.setStyleSheet("QProgressBar::chunk { background: #4a6f96; } "
                                    "QProgressBar { text-align: center; }")
        row.addWidget(self.progress, 1)
        self.badge = W.QLabel("IDLE")
        self.badge.setMinimumWidth(110)
        self.badge.setAlignment(QtCore.Qt.AlignCenter)
        row.addWidget(self.badge)

        main = W.QSplitter(QtCore.Qt.Horizontal)
        outer.addWidget(main, 1)
        left = W.QWidget()
        column = W.QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(W.QLabel("Records (Ctrl/Shift to select)"))
        self.records = W.QListWidget()
        self.records.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.records.itemSelectionChanged.connect(self.update_controls)
        column.addWidget(self.records)
        button("Select all", self.records.selectAll, column)
        main.addWidget(left)

        right = W.QSplitter(QtCore.Qt.Vertical)
        main.addWidget(right)
        main.setStretchFactor(1, 1)
        main.setSizes([180, 1200])
        chart_panel = self.build_charts()
        right.addWidget(self.cards_panel)
        right.addWidget(chart_panel)
        tabs = W.QTabWidget()
        tabs.addTab(self.build_log(), "Live log")
        tabs.addTab(self.build_results(), "Results")
        right.addWidget(tabs)
        # an explicit minimum overrides the widest text inside, so the side bar can always be dragged
        for panel in (self.cards_panel, chart_panel, tabs):
            panel.setMinimumWidth(300)
        tabs.setMinimumHeight(110)  # the results views must not squeeze the charts
        right.setStretchFactor(1, 1)
        right.setSizes([90, 820, 140])  # charts first; drag the bar up for logs and results
        self.splitters = [main, right, self.charts, self.splitters_results, self.splitters_ai]
        for splitter in self.splitters:  # wide, visible bars so it is obvious they can be dragged
            splitter.setHandleWidth(7)
        self.setStyleSheet("QSplitter::handle { background: #77777288; margin: 1px; } "
                           "QSplitter::handle:hover { background: #4a6f96; }")

    def build_charts(self):
        panel = W.QWidget()
        column = W.QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        self.cards_panel = W.QWidget()
        row = W.QHBoxLayout(self.cards_panel)
        row.setContentsMargins(0, 0, 0, 0)
        self.cards = {key: Card(title) for key, title in (
            ("hr", "Board HR (bpm)"), ("ref", "Reference HR (bpm)"), ("hrv", METRICS["hrv"]),
            ("regularity", METRICS["regularity"]), ("cycles", METRICS["cycles"]),
            ("delay", METRICS["delay"]), ("beats", "Board beats"), ("errors", METRICS["errors"]))}
        for card in self.cards.values():
            row.addWidget(card)
        row = W.QHBoxLayout()
        column.addLayout(row)
        self.freeze = W.QCheckBox("Pause view (inspect: drag to pan, wheel to zoom)")
        self.freeze.toggled.connect(self.freeze_changed)
        row.addWidget(self.freeze)
        self.span = labelled("&Window", spin(2, 600, 10, 0, " s"), row)
        self.legend_box = W.QCheckBox("Show legend")
        self.legend_box.setChecked(True)
        row.addWidget(self.legend_box)
        row.addStretch(1)
        self.lower = labelled("Lower chart", W.QComboBox(), row)
        for key, title in METRICS.items():
            self.lower.addItem(title, key)
        self.lower.currentIndexChanged.connect(self.mark_dirty)
        self.lower.currentIndexChanged.connect(lambda _: self.label_axes())
        legend = W.QWidget()  # hideable, to give the height to charts or results
        self.legend_box.toggled.connect(legend.setVisible)
        column.addWidget(legend)
        inside = W.QVBoxLayout(legend)
        inside.setContentsMargins(0, 0, 0, 0)
        self.toggles = W.QGridLayout()  # several rows, so the legend does not force a very wide window
        inside.addLayout(self.toggles)
        self.toggles.addWidget(W.QLabel("Legend (click to hide):"), 0, 0)
        self.explain = W.QLabel(EXPLAIN[None])
        self.explain.setWordWrap(True)
        inside.addWidget(self.explain)

        self.charts = W.QSplitter(QtCore.Qt.Vertical)  # one pane per chart: each can be resized
        column.addWidget(self.charts, 1)
        self.graphs, self.plots = [], []
        for title in ("Signal sent to board", "Heart rate", ""):
            graph = pg.PlotWidget()
            graph.setMinimumHeight(75 if title == "" else 45)  # the lowest one also holds the time axis
            self.charts.addWidget(graph)
            self.graphs.append(graph)
            plot = graph.getPlotItem()
            chart_title(plot, title)
            plot.showGrid(x=True, y=True, alpha=0.25)
            for side in ("left", "bottom"):
                plot.getAxis(side).enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(75)  # keeps the three time axes aligned
            plot.vb.setDefaultPadding(0.12)  # room for markers at the top and bottom
            if self.plots:
                plot.setXLink(self.plots[0])
            self.plots.append(plot)
        for plot in self.plots[:2]:  # the time axes are linked: number only the bottom one, save height
            plot.getAxis("bottom").setStyle(showValues=False)
            plot.getAxis("bottom").setHeight(8)
        for number, stretch in enumerate((2, 1, 1)):
            self.charts.setStretchFactor(number, stretch)
        self.charts.setSizes([360, 220, 260])
        signal_plot, hr_plot, metric_plot = self.plots
        signal_plot.setClipToView(True)
        signal_plot.setDownsampling(auto=True, mode="peak")
        colour = {key: value[0] for key, value in SERIES.items()}

        def dots(plot, key, **options):
            return plot.plot(pen=pg.mkPen(colour[key], width=2), symbol="o", symbolSize=4,
                             symbolBrush=colour[key], symbolPen=None, **options)

        self.curves = dict(
            signal=signal_plot.plot(pen=pg.mkPen(colour["signal"])),
            # the larger triangle sits behind the circle so both stay visible when they coincide
            reference=signal_plot.plot(pen=None, symbol="t", symbolSize=14, symbolBrush=colour["reference"]),
            board=signal_plot.plot(pen=None, symbol="o", symbolSize=9, symbolBrush=colour["board"]),
            hr=dots(hr_plot, "hr", connect="finite"),
            hr_ref=hr_plot.plot(pen=pg.mkPen(colour["hr_ref"], width=2, style=QtCore.Qt.DashLine),
                                connect="finite"),
            hr_low=hr_plot.plot(pen=None, symbol="o", symbolSize=9, symbolBrush=colour["hr_low"]),
            metric=dots(metric_plot, "metric"))
        for number, (key, curve) in enumerate(self.curves.items()):
            box = W.QCheckBox(SERIES[key][2])
            box.setIcon(legend_icon(*SERIES[key][:2]))
            box.setIconSize(QtCore.QSize(24, 14))
            box.setChecked(True)
            box.toggled.connect(curve.setVisible)
            self.toggles.addWidget(box, number // 4, number % 4 + 1)
        self.toggles.setColumnStretch(5, 1)
        self.mice = [pg.SignalProxy(graph.scene().sigMouseMoved, rateLimit=30,
                                    slot=functools.partial(self.mouse_moved, number))
                     for number, graph in enumerate(self.graphs)]
        # own info box: QToolTip is dismissed by Qt as soon as the mouse rests or leaves the point
        self.tip = W.QLabel(self)
        self.tip.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.tip.setMargin(6)
        self.tip.hide()
        self.tip_timer = QtCore.QTimer(self, interval=TIP_LINGER_MS, singleShot=True, timeout=self.tip.hide)
        for graph in self.graphs:
            graph.viewport().installEventFilter(self)
        return panel

    def build_log(self):
        panel = W.QWidget()
        column = W.QVBoxLayout(panel)
        row = W.QHBoxLayout()
        column.addLayout(row)
        self.levels = {}
        for level in LEVELS:
            box = self.levels[level] = W.QCheckBox(level)
            box.setChecked(True)
            box.toggled.connect(self.render_log)
            row.addWidget(box)
        self.search = W.QLineEdit(placeholderText="Search / keyword filter")
        self.search.textChanged.connect(self.render_log)
        row.addWidget(self.search, 1)
        self.autoscroll = W.QCheckBox("Auto-scroll")
        self.autoscroll.setChecked(True)
        row.addWidget(self.autoscroll)
        button("Clear", self.clear_logs, row)
        button("Export...", self.export_log, row)
        self.log_view = W.QPlainTextEdit(readOnly=True)
        self.log_view.setMaximumBlockCount(LOG_SHOW)
        self.log_view.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        self.log_view.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        column.addWidget(self.log_view)
        return panel

    def build_results(self):
        panel = W.QWidget()
        column = W.QVBoxLayout(panel)
        self.columns = ["record", "verdict", "reason", "ai_abnormal", "ai_agreement", "f1", "sensitivity", "precision", "matched",
                        "reference", "detected", "hr_mae", "board_errors", "malformed",
                        "lag_s", "seconds", "min_f1"]
        self.table = W.QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.show_ai)
        split = W.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.build_ai())
        split.setSizes([110, 260])
        self.splitters_results = split
        column.addWidget(split, 1)
        row = W.QHBoxLayout()
        column.addLayout(row)
        self.summary = W.QLabel("No results yet")
        row.addWidget(self.summary, 1)
        button("Export CSV...", self.export_results, row)
        return panel

    def build_ai(self):
        panel = W.QWidget()
        column = W.QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        self.ai_summary = W.QLabel("AI beat verdicts appear here after an ECG run.")
        self.ai_summary.setWordWrap(True)
        column.addWidget(self.ai_summary)
        split = self.splitters_ai = W.QSplitter(QtCore.Qt.Horizontal)
        column.addWidget(split, 1)

        timeline = W.QWidget()
        box = W.QVBoxLayout(timeline)
        box.setContentsMargins(0, 0, 0, 0)
        self.ai_graph = pg.PlotWidget(title="AI verdict for each beat")
        plot = self.ai_graph.getPlotItem()
        plot.getAxis("left").setTicks([[(i, name) for i, name in enumerate(AI_ROWS)]])
        plot.getAxis("left").setWidth(75)
        plot.setLabel("bottom", "Time in record (s)")
        plot.getAxis("bottom").enableAutoSIPrefix(False)
        plot.showGrid(x=True, y=True, alpha=0.25)
        plot.setYRange(-0.5, len(AI_ROWS) - 0.5, padding=0)
        plot.invertY(True)  # N on top
        self.ai_marks = {key: plot.plot(pen=None, symbol=symbol, symbolSize=10, symbolBrush=colour)
                         for key, (colour, symbol, _) in AI_MARKS.items()}
        box.addWidget(self.ai_graph, 1)
        key = W.QLabel(" &nbsp; ".join(f"<span style='color:{colour}'>&#9632;</span> {text}"
                                       for colour, _, text in AI_MARKS.values()) +
                       "<br>N normal, S supraventricular, V ventricular, B bundle branch block")
        key.setWordWrap(True)
        box.addWidget(key)
        split.addWidget(timeline)

        def table(title, columns):
            holder = W.QWidget()
            inner = W.QVBoxLayout(holder)
            inner.setContentsMargins(0, 0, 0, 0)
            inner.addWidget(W.QLabel(title))
            widget = W.QTableWidget(0, len(columns))
            widget.setHorizontalHeaderLabels(columns)
            widget.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
            inner.addWidget(widget)
            split.addWidget(holder)
            return widget

        self.ai_matrix = table("Counts: database label (rows) against AI verdict (columns)", list(AI_ROWS))
        self.ai_matrix.setRowCount(len(AI_TRUTH))
        self.ai_matrix.setVerticalHeaderLabels(list(AI_TRUTH))
        self.ai_matrix.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.ai_list = table("Beats to look at (abnormal, differing or rejected)",
                             ["time (s)", "AI says", "database says", "outcome"])
        self.ai_list.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        split.setSizes([600, 340, 380])
        return panel

    def show_ai(self):
        row = self.table.currentRow()
        if not 0 <= row < len(self.results):
            return
        result = self.results[row]
        report = result["ai"]
        beats = report["beats"] if report else []
        if not report:
            text = (f"{result['record']}: no AI verdicts. The CNN beat classifier is ECG only "
                    "(PPG has none), and a run that never started has none.")
        else:
            text = (f"<b>{result['record']}</b>: AI flagged abnormal beats: <b>{report['abnormal']}</b>. It "
                    f"agrees with the database on {report['agreement'].replace('/', ' of ', 1)} comparable "
                    f"beats, and correctly named {report['abnormal_found']} of {report['abnormal_checked']} "
                    f"abnormal ones it reported on. Rejected: {report['rejected']}. Data: {report['data']}. "
                    "Research classifier, not a diagnosis; it does not affect PASS/FAIL.")
        self.ai_summary.setText(text)
        for outcome, curve in self.ai_marks.items():
            chosen = [b for b in beats if b["outcome"] == outcome]
            curve.setData([b["time"] for b in chosen], [AI_ROWS.index(b["ai"]) for b in chosen])
        self.ai_graph.getPlotItem().enableAutoRange(x=True)
        for r, truth in enumerate(AI_TRUTH):
            for c, ai in enumerate(AI_ROWS):
                count = sum(b["database"] == truth and b["ai"] == ai for b in beats)
                item = W.QTableWidgetItem(str(count) if report else "")
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                if count and truth == ai:
                    item.setBackground(QtGui.QColor("#1a7f37"))
                    item.setForeground(QtGui.QColor("white"))
                self.ai_matrix.setItem(r, c, item)
        listed = [b for b in beats if not (b["outcome"] == "agrees" and b["ai"] == "N")]
        self.ai_list.setRowCount(len(listed))
        for r, beat in enumerate(listed):
            database = beat["database"] + (f" ({beat['symbol']})" if beat["symbol"] else "")
            for c, value in enumerate((f"{beat['time']:.2f}", beat["ai"], database, beat["outcome"])):
                self.ai_list.setItem(r, c, W.QTableWidgetItem(value))

    # ------------------------------------------------------------ actions
    def refresh_ports(self):
        from serial.tools import list_ports
        self.port.clear()
        ports = sorted(list_ports.comports(), key=lambda p: p.vid != 0x04B4)  # KitProg3 first
        for p in ports:
            self.port.addItem(f"{p.device} - {p.description}", p.device)
        self.port.addItem("Simulator (no hardware)", "SIMULATOR")

    def toggle_connection(self):
        if self.connected:
            self.engine.disconnect()
        else:
            self.engine.connect(self.port.currentData(), int(self.baud.currentText()))

    def choose_preset(self):
        if self.source.currentData():
            self.load_database(self.source.currentData())

    def browse(self):
        path = W.QFileDialog.getExistingDirectory(self, "Folder with WFDB records")
        if path:
            self.load_database(path)

    def load_database(self, path):
        self.database = None
        self.records.clear()
        self.info.setText(f"Loading {path} ...")
        self.update_controls()
        self.engine.load_database(path)

    def start(self):
        names = [item.text() for item in self.records.selectedItems()]
        self.engine.start(self.database, names, self.channel.currentText(), self.speed.value(),
                          self.seconds.value(), self.min_f1.value(),
                          HERE / "recordings" if self.record_box.isChecked() else None)

    def replay(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Recorded session", str(HERE / "recordings"),
                                                "Sessions (*.jsonl)")
        if path:
            self.engine.replay(path, self.speed.value(), self.min_f1.value())

    def ask_flash(self):
        mode = self.database["mode"]
        answer = W.QMessageBox.question(
            self, "Flash firmware", f"Write the {mode.upper()} firmware to the board? This replaces "
            "what is on it now and takes about 20 seconds.")
        if answer == W.QMessageBox.Yes:
            self.engine.flash(mode)

    def on_mismatch(self, mode, reason):
        if not self.can_flash:
            return
        # open(), not exec(): this runs inside tick() and must not start a nested event loop
        self.box = W.QMessageBox(W.QMessageBox.Warning, "Wrong firmware on the board",
                                 f"{reason}\n\nFlash the {mode.upper()} firmware now and restart the run?",
                                 W.QMessageBox.Yes | W.QMessageBox.No, self)
        self.box.finished.connect(lambda answer: self.flash_and_restart(mode, answer))
        self.box.open()

    def flash_and_restart(self, mode, answer):
        if answer == W.QMessageBox.Yes:
            self.restart_after_flash = True
            self.engine.flash(mode)

    def on_flashed(self, ok):
        restart, self.restart_after_flash = self.restart_after_flash, False
        if ok and restart and self.database:
            self.start()

    def clear_logs(self):
        self.logs.clear()
        self.log_view.clear()

    def matches(self, entry):
        level, text = entry
        return self.levels[level].isChecked() and self.search.text().lower() in text.lower()

    def render_log(self):
        shown = collections.deque((t for lv, t in self.logs if self.matches((lv, t))), LOG_SHOW)
        self.log_view.setPlainText("\n".join(shown))
        self.scroll_log()

    def scroll_log(self):
        if self.autoscroll.isChecked():
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def save_path(self, title, name):
        return W.QFileDialog.getSaveFileName(self, title, str(HERE / name))[0]

    def export_log(self, _=False, path=None):
        path = path or self.save_path("Export filtered log", "board_log.txt")
        if path:
            self.write_file(path, lambda f: f.writelines(
                t + "\n" for lv, t in self.logs if self.matches((lv, t))))

    def export_results(self, _=False, path=None):
        path = path or self.save_path("Export results", "results.csv")
        if path:
            def write(handle):
                writer = csv.DictWriter(handle, self.columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(self.results)
            self.write_file(path, write)

    def write_file(self, path, write):
        try:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                write(handle)
        except OSError as error:
            self.notify(f"Could not save: {error}")

    def notify(self, text):
        self.statusBar().setStyleSheet("color: white; background: #c62828")
        self.statusBar().showMessage(text, 15000)
        QtCore.QTimer.singleShot(15000, lambda: self.statusBar().setStyleSheet(""))

    def set_theme(self, dark):
        app = W.QApplication.instance()
        app.setStyle("Fusion")
        app.styleHints().setColorScheme(QtCore.Qt.ColorScheme.Dark if dark else QtCore.Qt.ColorScheme.Light)
        background, foreground = ("#1a1a19", "#d8d8d4") if dark else ("#ffffff", "#222220")
        for graph in (*self.graphs, self.ai_graph):
            graph.setBackground(background)
        for number, plot in enumerate(self.plots):
            for side in ("left", "bottom"):
                plot.getAxis(side).setPen(foreground)
                plot.getAxis(side).setTextPen(foreground)
            plot.titleLabel.setAttr("color", foreground)
            plot.titleLabel.setText(plot.titleLabel.text)
        for side in ("left", "bottom"):
            axis = self.ai_graph.getPlotItem().getAxis(side)
            axis.setPen(foreground)
            axis.setTextPen(foreground)
        self.foreground = foreground
        self.tip.setStyleSheet(f"background: {background}; color: {foreground}; border: 1px solid {foreground}")
        self.label_axes()

    def label_axes(self):
        if not hasattr(self, "foreground"):
            return
        kind = self.record.get("kind") if self.record else None
        key = self.lower.currentData()
        style = {"color": self.foreground}
        for plot, unit in zip(self.plots, ("counts", "bpm", AXIS[key])):
            plot.getAxis("left").setLabel(unit, **style)
        chart_title(self.plots[0], SIGNAL_TITLE.get(kind, SIGNAL_TITLE[None]))
        self.plots[2].getAxis("bottom").setLabel("Time in record (s), same for all three charts", **style)
        chart_title(self.plots[2], METRICS[key])

    # ------------------------------------------------------------ tooltips
    def mouse_moved(self, number, event):
        text = self.tooltip_at(number, event[0])
        if not text:
            self.linger()
            return
        self.tip_timer.stop()
        self.tip.setText(text)
        self.tip.adjustSize()
        graph = self.graphs[number]
        at = graph.mapTo(self, graph.mapFromScene(event[0]))
        x, y = at.x() + 16, at.y() + 16
        if x + self.tip.width() > self.width():
            x = at.x() - 16 - self.tip.width()
        if y + self.tip.height() > self.height():
            y = at.y() - 16 - self.tip.height()
        self.tip.move(max(0, x), max(0, y))
        self.tip.show()
        self.tip.raise_()

    def linger(self):
        if self.tip.isVisible() and not self.tip_timer.isActive():
            self.tip_timer.start()

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Leave:
            self.linger()
        return super().eventFilter(watched, event)

    def tooltip_at(self, number, position):
        """Text for whatever is within HOVER_PIXELS of a scene position, else None."""
        groups = (("board", "reference", "signal"), ("hr_low", "hr", "hr_ref"), ("metric",))
        for plot, keys in ((self.plots[number], groups[number]),):
            view = plot.vb
            if self.record is None or not view.sceneBoundingRect().contains(position):
                continue
            mouse = view.mapSceneToView(position)
            width, height = view.viewPixelSize()
            if not (0 < width < np.inf and 0 < height < np.inf):  # pane dragged shut
                continue
            found = []
            for key in keys:
                curve = self.curves[key]
                if key == "signal" and found:  # a marker wins over the line under it
                    break
                if not curve.isVisible() or curve.xData is None or not len(curve.xData):
                    continue
                x, y = np.asarray(curve.xData, float), np.asarray(curve.yData, float)
                near = np.flatnonzero((np.abs(x - mouse.x()) <= HOVER_PIXELS * width) & np.isfinite(y))
                index = None
                if len(near):
                    distance = np.hypot((x[near] - mouse.x()) / width, (y[near] - mouse.y()) / height)
                    if distance.min() <= HOVER_PIXELS:
                        index = near[np.argmin(distance)]
                if index is None and key not in ("board", "reference", "hr_low"):
                    # between two points of a line: report the closer of the two
                    right = int(np.searchsorted(x, mouse.x()))
                    if 0 < right < len(x) and np.isfinite(y[right - 1:right + 1]).all():
                        on_line = np.interp(mouse.x(), x[right - 1:right + 1], y[right - 1:right + 1])
                        if abs(on_line - mouse.y()) <= HOVER_PIXELS * height:
                            index = min((right - 1, right), key=lambda i: abs(x[i] - mouse.x()))
                if index is not None:
                    found.append(self.describe(key, float(x[index]), float(y[index])))
            return "<hr>".join(found) or None
        return None

    def describe(self, key, at, value):
        record = self.record
        fs, mode, refs = record["fs"], record["mode"], record["refs"]
        sample = int(round(at * fs))
        title = f"<b>{SERIES[key][2]}</b>"
        where = f"time {at:.3f} s, sample {sample:,}"
        amplitude = f"signal value {value:,.0f} counts"
        if record.get("kind") == "mitbih":
            amplitude += f" ({value / 1024:.3f} mV)"
        if key == "signal":
            lines = [title, where, amplitude]
        elif key == "reference":
            number = int(np.argmin(np.abs(refs - at)))
            lines = [title, "Heartbeat annotated in the database" if mode == "ecg" else
                     "R peak of the ECG recorded with this PPG; the pulse arrives later", where, amplitude]
            if record.get("symbols"):
                lines.append(f"annotation symbol: {record['symbols'][number]}")
            if number:
                gap = (refs[number] - refs[number - 1]) * 1000
                lines.append(f"{gap:.0f} ms after the previous reference beat")
        elif key == "board":
            lines = [title, "Heartbeat (QRS / R peak) detected by the board" if mode == "ecg" else
                     "PPG systolic pulse peak detected by the board (a dip in light intensity)",
                     where, amplitude]
            info = self.beat_info.get(sample, {})
            if "delay" in info:
                lines.append(f"reported {info['delay']:.2f} s of signal after the beat")
            earlier = [t for t in self.beats if t < at - 0.5 / fs]
            if earlier:
                lines.append(f"{(at - max(earlier)) * 1000:.0f} ms after the previous board beat")
            if mode == "ecg" and len(refs):
                offset = at - refs[np.argmin(np.abs(refs - at))]
                verdict = ("within the 150 ms match limit" if abs(offset) <= e.common.TOLERANCE
                           else "no match within 150 ms")
                lines.append(f"nearest reference beat: {offset * 1000:+.0f} ms off ({verdict})")
            elif len(before := refs[refs <= at]):
                lines.append(f"{(at - before[-1]) * 1000:.0f} ms after the preceding ECG reference beat")
            if "BEAT" in info:
                lines.append(f"beat class: {BEAT_CLASSES.get(info['BEAT'], info['BEAT'])}")
            if info.get("QUALITY"):
                flags = [name for bit, name in QUALITY_BITS.items() if info["QUALITY"] & bit]
                lines.append(f"signal quality warning: {', '.join(flags) or info['QUALITY']}")
        elif key in ("hr", "hr_ref", "hr_low"):
            lines = [title, where, f"<b>{value:.1f} bpm</b>"]
            if key == "hr_ref":
                lines.append("computed on the PC from up to 8 annotated beat intervals")
            elif mode == "ecg":
                lines.append("computed on the PC from up to 8 intervals between board beats")
            else:
                lines.append("reported by the board once per 3 s analysis window")
            if key == "hr_low":
                regularity = self.regularity[int(np.argmin(np.abs(np.asarray(self.hr[0]) - at)))]
                lines.append(f"<b>low-confidence</b>: pulse regularity {regularity}%, below "
                             f"{e.PPG_MIN_REGULARITY}%. Do not rely on this value.")
            if self.hr[0]:
                nearest = int(np.argmin(np.abs(np.asarray(self.hr[0]) - at)))
                other = self.hr[1 if key == "hr_ref" else 2][nearest]
                if np.isfinite(other):
                    name = "board" if key == "hr_ref" else "reference"
                    if key == "hr_ref" and self.doubtful(self.regularity[nearest]):
                        name = "board (low confidence)"
                    lines.append(f"{name} at this time: {other:.1f} bpm (difference {abs(value - other):.1f})")
        else:
            metric = self.lower.currentData()
            lines = [f"<b>{METRICS[metric]}</b>", where, f"<b>{value:,.4g}</b>", ABOUT[metric]]
        return "<br>".join(lines)

    # ------------------------------------------------------------ data
    def new_data(self, record):
        """Chart histories; bounded by the length of one record."""
        self.record, self.sent, self.dirty = record, 0, True
        self.beats, self.beat_info = [], {}
        self.hr, self.regularity = [[], [], []], []
        self.metrics = {key: ([], []) for key in METRICS}

    def mark_dirty(self):
        self.dirty = True

    def freeze_changed(self, frozen):
        self.plots[0].enableAutoRange(y=not frozen)
        self.dirty = True
        self.draw(everything=frozen)

    def tick(self):
        lines = []
        # bounded per frame so a flood cannot starve painting; the rest waits for the next frame
        deadline = time.monotonic() + 0.015
        while time.monotonic() < deadline:
            try:
                kind, *args = self.engine.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                level, text, when = args
                text = f"{time.strftime('%H:%M:%S', time.localtime(when))}.{int(when % 1 * 1000):03d} " \
                       f"{level:5s} {text}"
                self.logs.append((level, text))
                lines.append((level, text))
            else:
                getattr(self, f"on_{kind}")(*args)
        shown = [text for level, text in lines[-LOG_SHOW:] if self.matches((level, text))]
        if shown:
            bar = self.log_view.verticalScrollBar()
            position = bar.value()
            self.log_view.appendPlainText("\n".join(shown))
            if self.autoscroll.isChecked():
                self.scroll_log()
            else:
                bar.setValue(position)
        if self.dirty and not self.freeze.isChecked():
            self.draw()
        self.show_health()

    def draw(self, everything=False):
        self.dirty = False
        record = self.record
        if record is None:
            return
        fs, signal = record["fs"], record["signal"]
        now = self.sent / fs
        start = 0 if everything else max(0.0, now - self.span.value())
        first = int(start * fs)
        self.curves["signal"].setData(np.arange(first, self.sent) / fs, signal[first:self.sent])
        for key, times in (("reference", record["refs"]), ("board", np.asarray(self.beats))):
            visible = times[(times >= start) & (times < now)]
            index = np.minimum((visible * fs).astype(int), len(signal) - 1)
            self.curves[key].setData(visible, signal[index] if len(index) else [])
        low = [self.doubtful(r) for r in self.regularity]
        trusted = [np.nan if bad else value for value, bad in zip(self.hr[1], low)]
        grey = [(at, value) for at, value, bad in zip(self.hr[0], self.hr[1], low) if bad and np.isfinite(value)]
        self.curves["hr_low"].setData([at for at, _ in grey], [value for _, value in grey])
        for key, values in (("hr", trusted), ("hr_ref", self.hr[2])):
            known = np.isfinite(values).any()  # an all-gap series makes pyqtgraph warn
            self.curves[key].setData(self.hr[0] if known else [], values if known else [])
        key = self.lower.currentData()
        self.curves["metric"].setData(*self.metrics[key])
        if not everything:
            self.plots[0].setXRange(start, max(now, start + self.span.value()), padding=0)

    def on_database(self, database, error):
        if error:
            self.info.setText(f"Invalid database: {error}")
            self.notify(f"Invalid database: {error}")
            return
        self.database = database
        skipped = f", {len(database['skipped'])} unsupported skipped" if database["skipped"] else ""
        self.info.setText(
            f"OK: {database['kind']} ({database['mode'].upper()}), {len(database['records'])} records, "
            f"{database['seconds'] / 60:.0f} min, {database['annotations']:,} annotations{skipped} - "
            f"{database['path']}")
        self.records.clear()
        self.records.addItems(database["records"])
        self.records.setCurrentRow(0)
        limit = self.limits[database["kind"]]
        self.min_f1.setValue(limit["min_f1"])
        self.speed.setMaximum(e.MAX_SPEED[database["mode"]])
        self.lower.setCurrentIndex(self.lower.findData("hrv" if database["mode"] == "ecg" else "regularity"))
        self.update_controls()

    def on_connection(self, connected, name, can_flash):
        self.connected, self.last_rx, self.can_flash = connected, None, can_flash
        self.update_controls()

    def on_state(self, state):
        self.state = state
        if state != "idle":
            self.set_badge(state.upper())
        elif self.badge.text() in ("RUNNING", "PAUSED", "FLASHING"):
            self.set_badge("IDLE")
        self.update_controls()

    def on_record(self, record, number, total):
        self.new_data(record)
        self.tip.hide()
        self.label_axes()
        self.explain.setText(EXPLAIN[record["mode"]])
        self.freeze.setChecked(False)
        for card in self.cards.values():
            card.clear()
        self.cards["beats"].set(0, False)
        self.cards["errors"].set(0, False)
        self.progress.setRange(0, len(record["signal"]))
        self.progress.setValue(0)
        self.progress.setFormat(f"{record['name']}  ({number}/{total})  %p%")
        for plot in self.plots[1:]:
            plot.enableAutoRange(y=True)

    def on_progress(self, sent):
        self.sent, self.dirty = sent, True
        self.progress.setValue(sent)

    def on_note(self, index, kind, value):
        self.beat_info.setdefault(index, {})[kind] = value

    def on_peak(self, at, index, delay):
        self.beat_info.setdefault(index, {})["delay"] = delay
        self.beats.append(at)
        self.cards["beats"].set(len(self.beats), False)
        self.dirty = True

    @staticmethod
    def doubtful(regularity):
        return regularity is not None and regularity < e.PPG_MIN_REGULARITY  # ECG sends none

    def on_hr(self, at, board, reference, regularity):
        self.regularity.append(regularity)
        for series, value in zip(self.hr, (at, board, reference)):
            series.append(value)
        low = self.doubtful(regularity)
        card = self.cards["hr"]
        card.set(board, extremes=not low)
        card.value.setEnabled(not low)  # greyed like the chart point
        if low:
            card.range.setText(f"low confidence (regularity {regularity}%)")
        elif card.low is None:
            card.range.setText(" ")
        self.cards["ref"].set(reference)
        self.dirty = True

    def on_metric(self, key, at, value):
        self.metrics[key][0].append(at)
        self.metrics[key][1].append(value)
        self.cards[key].set(value)
        self.dirty = True

    def on_result(self, result):
        self.results.append(result)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, key in enumerate(self.columns):
            value = result[key]
            item = W.QTableWidgetItem(f"{value:.3f}" if isinstance(value, float) else str(value))
            if key == "verdict" and value in BADGE:
                item.setBackground(QtGui.QColor(BADGE[value]))
                item.setForeground(QtGui.QColor("white"))
            self.table.setItem(row, column, item)
        self.table.item(row, self.columns.index("reason")).setToolTip(result["reason"])
        self.badge.setToolTip(result["reason"])
        self.table.selectRow(row)
        self.table.scrollToBottom()
        passed = sum(r["verdict"] == "PASS" for r in self.results)
        failed = sum(r["verdict"] == "FAIL" for r in self.results)
        self.summary.setText(f"{passed} passed, {failed} failed, {len(self.results) - passed - failed} other")
        self.set_badge(result["verdict"])

    def on_rx(self, size, when):
        self.last_rx = when
        self.rx_bytes.append((when, size))

    def on_alert(self, text):
        self.notify(text)

    def set_badge(self, text):
        self.badge.setText(text)
        self.badge.setStyleSheet(f"font-weight: bold; padding: 4px; color: white; "
                                 f"background: {BADGE.get(text, '#55555a')}")

    def show_health(self):
        now = time.monotonic()
        while self.rx_bytes and now - self.rx_bytes[0][0] > 2:
            self.rx_bytes.popleft()
        rate = sum(size for _, size in self.rx_bytes) / 2
        age = None if self.last_rx is None else now - self.last_rx
        if not self.connected:
            colour, text = "#8a8a86", "Disconnected"
        elif self.state == "flashing":
            colour, text = "#2a78d6", "Flashing firmware, do not unplug the board"
        elif self.state != "running":
            colour, text = "#2a78d6", "Connected, idle (board replies only while samples are sent)"
        elif age is not None and age < 2:
            colour, text = "#1a7f37", f"Live: {rate:,.0f} B/s, last data {age:.1f} s ago"
        else:
            # PPG mode reports once per 3 s of signal, so short gaps at low speed are normal
            colour, text = "#b26a00", "Waiting for board data" + (f" ({age:.0f} s)" if age else "")
        self.health.setText(f"<span style='color:{colour}'>&#9679;</span> {text}")

    def update_controls(self):
        idle, running = self.state == "idle", self.state in ("running", "paused")
        self.connect_button.setEnabled(self.state != "flashing")
        self.flash_button.setEnabled(bool(self.can_flash and idle and self.database))
        self.flash_button.setText(f"Flash {self.database['mode'].upper()} firmware" if self.database
                                  else "Flash firmware")
        self.connect_button.setText("Disconnect" if self.connected else "Connect")
        for widget in (self.port, self.baud):
            widget.setEnabled(not self.connected)
        self.reset_button.setEnabled(self.connected and idle)
        self.start_button.setEnabled(bool(self.connected and idle and self.database
                                          and self.records.selectedItems()))
        self.pause_button.setEnabled(running)
        self.pause_button.setText("Resume" if self.state == "paused" else "Pause")
        self.stop_button.setEnabled(running)
        self.replay_button.setEnabled(idle)
        self.channel.setEnabled(idle and bool(self.database) and self.database["kind"] == "ptt")

    def closeEvent(self, event):
        if self.state == "flashing":
            self.notify("Wait for flashing to finish before closing")
            event.ignore()
            return
        self.timer.stop()
        self.engine.shutdown()
        super().closeEvent(event)


if __name__ == "__main__":
    application = W.QApplication(sys.argv)
    window = Window()
    window.showMaximized()
    sys.exit(application.exec())
