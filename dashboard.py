"""Clash Rekt Bot-inspired PySide6 desktop dashboard for COC AI Bot (Google Play Games on PC)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ai_client import OpenAIVisionClient, draw_coordinate_grid
from bot_engine import LOGS_DIR, BotEngine, SessionStats
from capture import capture_window, find_game_window, zoom_out_village
from config_store import (
    PROVIDER_PRESETS,
    export_settings_file,
    import_settings_file,
    load_config,
    save_config,
)
from discord_notifier import (
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_SUCCESS,
    COLOR_WARNING,
    DiscordNotifier,
    DiscordRemoteController,
)

APP_VERSION = "2.5.0"

ATTACK_STRATEGIES = [
    "50% Loot Maxxing",
    "Balanced Farming",
    "Sneaky Goblins / Collectors",
    "Air Spam (Dragons / E-Drags)",
    "Custom",
]

LOOT_MATCH_MODES = [
    ("Any threshold (or combined G+E)", "either"),
    ("All non-zero thresholds", "all"),
    ("Combined Gold + Elixir", "combined"),
]

SCHEMES: Dict[str, Dict[str, str]] = {
    "night": {
        "name": "Rekt Night",
        "bg": "#0B0E1A",
        "sidebar": "#0D1120",
        "surface": "#131830",
        "surface2": "#1B2142",
        "surface3": "#252C55",
        "border": "#2C3463",
        "text": "#ECEFFA",
        "muted": "#A3ABCF",
        "faint": "#6E77A3",
        "primary": "#FF3B5C",
        "primary_hover": "#FF6079",
        "primary_text": "#FFFFFF",
        "gold": "#FFB938",
        "success": "#22D39A",
        "warning": "#FFB938",
        "danger": "#FF3B5C",
        "info": "#4CC2FF",
        "elixir": "#D57BFF",
        "track_off": "#3A4273",
        "knob": "#FFFFFF",
        "log_bg": "#080A14",
    },
    "day": {
        "name": "Rekt Day",
        "bg": "#F3F5FB",
        "sidebar": "#E9EDF7",
        "surface": "#FFFFFF",
        "surface2": "#EEF1F9",
        "surface3": "#E1E6F3",
        "border": "#CDD3E6",
        "text": "#141831",
        "muted": "#4C5478",
        "faint": "#7A82A6",
        "primary": "#D81E45",
        "primary_hover": "#EE3158",
        "primary_text": "#FFFFFF",
        "gold": "#B97800",
        "success": "#0E9F6E",
        "warning": "#B97800",
        "danger": "#D81E45",
        "info": "#0B79C2",
        "elixir": "#9333EA",
        "track_off": "#B9C0D8",
        "knob": "#FFFFFF",
        "log_bg": "#FFFFFF",
    },
    "contrast": {
        "name": "High Contrast",
        "bg": "#000000",
        "sidebar": "#050505",
        "surface": "#080808",
        "surface2": "#121212",
        "surface3": "#1E1E1E",
        "border": "#FFFFFF",
        "text": "#FFFFFF",
        "muted": "#E5E5E5",
        "faint": "#B8B8B8",
        "primary": "#FFE500",
        "primary_hover": "#FFF27A",
        "primary_text": "#000000",
        "gold": "#FFE500",
        "success": "#3DFF8B",
        "warning": "#FFE500",
        "danger": "#FF5C5C",
        "info": "#5CD6FF",
        "elixir": "#F0A8FF",
        "track_off": "#5A5A5A",
        "knob": "#FFFFFF",
        "log_bg": "#000000",
    },
}


def build_stylesheet(scheme_key: str) -> str:
    c = SCHEMES.get(scheme_key, SCHEMES["night"])
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg']};
        color: {c['text']};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}
    QFrame#Sidebar {{
        background-color: {c['sidebar']};
        border-right: 1px solid {c['border']};
    }}
    QFrame#Card {{
        background-color: {c['surface']};
        border: 1px solid {c['border']};
        border-radius: 14px;
    }}
    QFrame#StatCard {{
        background-color: {c['surface']};
        border: 1px solid {c['border']};
        border-radius: 12px;
    }}
    QFrame#SubCard {{
        background-color: {c['surface2']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}
    QLabel {{
        background: transparent;
    }}
    QLabel#PageTitle {{
        font-size: 26px;
        font-weight: 900;
        letter-spacing: 0.8px;
        color: {c['text']};
    }}
    QLabel#PageSubtitle {{
        font-size: 13px;
        color: {c['muted']};
    }}
    QLabel#CardTitle {{
        font-size: 15px;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel#CardSub {{
        font-size: 12px;
        color: {c['muted']};
    }}
    QLabel#StatLabel {{
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.7px;
        color: {c['muted']};
    }}
    QLabel#StatValue {{
        font-size: 24px;
        font-weight: 800;
        color: {c['text']};
    }}
    QLabel#StatSub {{
        font-size: 11.5px;
        color: {c['muted']};
    }}
    QLabel#StatusPill {{
        border-radius: 11px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 700;
        border: 1px solid {c['border']};
        background-color: {c['surface2']};
        color: {c['muted']};
    }}
    QPushButton {{
        background-color: {c['surface2']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 10px;
        padding: 8px 14px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {c['surface3']};
    }}
    QPushButton:disabled {{
        color: {c['faint']};
        background-color: {c['surface']};
    }}
    QPushButton#PrimaryBtn {{
        background-color: {c['primary']};
        color: {c['primary_text']};
        border: 1px solid {c['primary']};
        font-weight: 800;
        font-size: 14px;
        padding: 10px 18px;
        border-radius: 12px;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {c['primary_hover']};
        border-color: {c['primary_hover']};
    }}
    QPushButton#PrimaryBtn:disabled {{
        background-color: {c['surface2']};
        color: {c['faint']};
        border-color: {c['border']};
    }}
    QPushButton#DangerBtn {{
        background-color: transparent;
        color: {c['danger']};
        border: 1px solid {c['danger']};
        font-weight: 700;
        border-radius: 10px;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: {c['surface2']};
    }}
    QPushButton#NavBtn {{
        text-align: left;
        padding: 10px 14px;
        border-radius: 10px;
        border: 1px solid transparent;
        background: transparent;
        color: {c['muted']};
        font-size: 13.5px;
        font-weight: 600;
    }}
    QPushButton#NavBtn:hover {{
        background-color: {c['surface2']};
        color: {c['text']};
    }}
    QPushButton#NavBtn:checked {{
        background-color: {c['surface3']};
        color: {c['text']};
        border-left: 4px solid {c['primary']};
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
        background-color: {c['surface2']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 9px;
        padding: 7px 10px;
        selection-background-color: {c['primary']};
        selection-color: {c['primary_text']};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {{
        border: 1.5px solid {c['primary']};
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['surface2']};
        color: {c['text']};
        selection-background-color: {c['primary']};
        selection-color: {c['primary_text']};
        border: 1px solid {c['border']};
    }}
    QPlainTextEdit#LogView {{
        background-color: {c['log_bg']};
        font-family: "Cascadia Code", "Consolas", monospace;
        font-size: 12px;
        border-radius: 10px;
        padding: 10px;
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {c['surface3']};
        border-radius: 5px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {c['border']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """


class ToggleSwitch(QPushButton):
    """Pill-style toggle switch matching Clash Rekt Bot's Quick Switches."""

    def __init__(self, checked: bool = False, scheme_key: str = "night", parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self._scheme_key = scheme_key
        self.setFixedSize(46, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_scheme(self, scheme_key: str) -> None:
        self._scheme_key = scheme_key
        self.update()

    def paintEvent(self, _event) -> None:
        c = SCHEMES.get(self._scheme_key, SCHEMES["night"])
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        radius = h / 2.0

        if not self.isEnabled():
            track_color = QColor(c["surface3"])
        elif self.isChecked():
            track_color = QColor(c["primary"])
        else:
            track_color = QColor(c["track_off"])

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track_color)
        p.drawRoundedRect(0, 0, w, h, radius, radius)

        if self.isChecked():
            p.setPen(QPen(QColor(c["primary_text"]), 1.8))
            p.drawLine(11, 8, 11, h - 8)

        margin = 3
        knob_d = h - 2 * margin
        knob_x = w - knob_d - margin if self.isChecked() else margin
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(c["knob"]))
        p.drawEllipse(int(knob_x), margin, int(knob_d), int(knob_d))
        p.end()


class EngineSignals(QObject):
    log_received = Signal(str, str)
    stats_updated = Signal(object)
    frame_updated = Signal(object, object)
    state_changed = Signal(bool, bool)
    api_test_finished = Signal(bool, str)
    discord_test_finished = Signal(bool, str)
    discord_command_received = Signal(str, str, str)


def _fmt_int(val: Optional[int]) -> str:
    if val is None:
        return "—"
    return f"{val:,}"


def _bgr_to_qpixmap(frame_bgr: np.ndarray, max_w: int = 520, max_h: int = 290) -> QPixmap:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(
        max_w,
        max_h,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


class COCDashboardWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg: Dict[str, Any] = load_config()
        self.theme_key: str = self.cfg.get("theme", "night")
        self._logs: List[tuple[str, str]] = []
        self._switches: List[ToggleSwitch] = []
        self._switch_pairs: Dict[str, List[ToggleSwitch]] = {}
        self._lockable_widgets: List[QWidget] = []
        self._last_stats = SessionStats()

        self.setWindowTitle(f"COC AI Bot v{APP_VERSION} — Google Play Games")
        self.resize(1180, 760)
        self.setMinimumSize(980, 660)

        assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
        self._logo_png_path = os.path.join(assets_dir, "logo.png")
        icon_path = os.path.join(assets_dir, "logo.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        elif os.path.exists(self._logo_png_path):
            self.setWindowIcon(QIcon(self._logo_png_path))

        self.signals = EngineSignals()
        self.signals.log_received.connect(self._on_log)
        self.signals.stats_updated.connect(self._on_stats)
        self.signals.frame_updated.connect(self._on_frame)
        self.signals.state_changed.connect(self._on_state_change)
        self.signals.api_test_finished.connect(self._on_api_test_result)
        self.signals.discord_test_finished.connect(self._on_discord_test_result)
        self.signals.discord_command_received.connect(self._on_discord_command)

        self.engine = BotEngine(
            on_log=lambda lvl, line: self.signals.log_received.emit(lvl, line),
            on_stats=lambda st: self.signals.stats_updated.emit(st),
            on_frame=lambda img, dec: self.signals.frame_updated.emit(img, dec),
            on_state_change=lambda r, p: self.signals.state_changed.emit(r, p),
        )
        self.discord_remote = DiscordRemoteController(
            on_command=lambda cmd, arg, author: self.signals.discord_command_received.emit(cmd, arg, author),
            on_log=lambda lvl, line: self.signals.log_received.emit(lvl, line),
        )

        self._build_ui()
        self._load_cfg_into_ui()
        self._apply_theme(self.theme_key)
        self._sync_discord_remote()

        self._runtime_timer = QTimer(self)
        self._runtime_timer.setInterval(1000)
        self._runtime_timer.timeout.connect(self._tick_runtime)
        self._runtime_timer.start()

        self._on_log("INFO", f"{time.strftime('%H:%M:%S')} [INFO] COC AI Bot v{APP_VERSION} ready (Google Play Games on PC)")
        self._on_log("INFO", f"{time.strftime('%H:%M:%S')} [INFO] Configure your OpenAI-compatible API key in 'AI & API', open Clash of Clans, then click Start bot.")

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        main_layout.addWidget(self._build_sidebar())

        self.pages = QStackedWidget()
        self.pages.addWidget(self._wrap_scroll(self._build_dashboard_page()))
        self.pages.addWidget(self._wrap_scroll(self._build_attack_page()))
        self.pages.addWidget(self._wrap_scroll(self._build_ai_page()))
        self.pages.addWidget(self._wrap_scroll(self._build_memory_page()))
        self.pages.addWidget(self._wrap_scroll(self._build_automation_page()))
        self.pages.addWidget(self._wrap_scroll(self._build_schedule_page()))
        self.pages.addWidget(self._wrap_scroll(self._build_discord_page()))
        self.pages.addWidget(self._wrap_scroll(self._build_gpg_page()))
        self.pages.addWidget(self._build_logs_page())
        self.pages.addWidget(self._wrap_scroll(self._build_appearance_page()))
        main_layout.addWidget(self.pages, 1)

        self.nav_buttons[0].setChecked(True)
        self.pages.setCurrentIndex(0)

    def _wrap_scroll(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(240)
        lay = QVBoxLayout(sidebar)
        lay.setContentsMargins(16, 18, 16, 16)
        lay.setSpacing(8)

        # Brand header with logo emblem
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        if os.path.exists(self._logo_png_path):
            logo_lbl = QLabel()
            pix = QPixmap(self._logo_png_path).scaled(
                44,
                44,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            logo_lbl.setPixmap(pix)
            logo_lbl.setFixedSize(46, 46)
            brand_row.addWidget(logo_lbl)

        brand_lbl = QLabel(
            '<span style="font-size:20px;font-weight:900;letter-spacing:0.6px;">'
            'CLASH <span style="color:#FF3B5C;">AI</span><br>'
            '<span style="color:#FFB938;">BOT</span></span>'
        )
        brand_lbl.setTextFormat(Qt.TextFormat.RichText)
        brand_row.addWidget(brand_lbl, 1)
        lay.addLayout(brand_row)

        ver_lbl = QLabel(f"v{APP_VERSION} · OpenAI Vision")
        ver_lbl.setObjectName("PageSubtitle")
        lay.addWidget(ver_lbl)
        lay.addSpacing(10)

        # Navigation buttons
        nav_items = [
            "⊞  Dashboard",
            "⚔  Attack",
            "✦  AI & API",
            "🧠  Memory",
            "⚙  Automation",
            "⏱  Schedule",
            "💬  Discord",
            "🎮  Google Play Games",
            "☰  Logs",
            "☀  Appearance & Backup",
        ]
        self.nav_buttons: List[QPushButton] = []
        for idx, text in enumerate(nav_items):
            btn = QPushButton(text)
            btn.setObjectName("NavBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, i=idx: self._switch_page(i))
            lay.addWidget(btn)
            self.nav_buttons.append(btn)

        lay.addStretch(1)

        # Bottom status & controls
        self.sidebar_pill = QLabel("● Idle")
        self.sidebar_pill.setObjectName("StatusPill")
        self.sidebar_pill.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        lay.addWidget(self.sidebar_pill)

        self.sidebar_target = QLabel("Google Play Games · Clash of Clans")
        self.sidebar_target.setObjectName("CardSub")
        self.sidebar_target.setWordWrap(True)
        lay.addWidget(self.sidebar_target)
        lay.addSpacing(4)

        self.sidebar_start_btn = QPushButton("▶  Start bot")
        self.sidebar_start_btn.setObjectName("PrimaryBtn")
        self.sidebar_start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_start_btn.clicked.connect(self._start_bot)
        lay.addWidget(self.sidebar_start_btn)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.sidebar_pause_btn = QPushButton("⏸ Pause")
        self.sidebar_pause_btn.setEnabled(False)
        self.sidebar_pause_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_pause_btn.clicked.connect(self._toggle_pause)
        row.addWidget(self.sidebar_pause_btn)

        self.sidebar_stop_btn = QPushButton("■ Stop")
        self.sidebar_stop_btn.setObjectName("DangerBtn")
        self.sidebar_stop_btn.setEnabled(False)
        self.sidebar_stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_stop_btn.clicked.connect(self._stop_bot)
        row.addWidget(self.sidebar_stop_btn)
        lay.addLayout(row)

        return sidebar

    def _make_card(self, obj_name: str = "Card") -> QFrame:
        card = QFrame()
        card.setObjectName(obj_name)
        return card

    def _make_stat_card(self, label_text: str, value_text: str, sub_text: str = "", accent: str = "") -> tuple[QFrame, QLabel, QLabel]:
        card = self._make_card("StatCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(4)

        lbl = QLabel(label_text)
        lbl.setObjectName("StatLabel")
        if accent:
            lbl.setStyleSheet(f"color: {accent};")
        lay.addWidget(lbl)

        val = QLabel(value_text)
        val.setObjectName("StatValue")
        lay.addWidget(val)

        sub = QLabel(sub_text)
        sub.setObjectName("StatSub")
        lay.addWidget(sub)
        return card, val, sub

    def _make_toggle_row(self, key: str, label: str, hint: str = "") -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)

        txt_col = QVBoxLayout()
        txt_col.setSpacing(1)
        lbl = QLabel(label)
        lbl.setStyleSheet("font-weight: 600;")
        txt_col.addWidget(lbl)
        if hint:
            h_lbl = QLabel(hint)
            h_lbl.setObjectName("CardSub")
            txt_col.addWidget(h_lbl)
        row.addLayout(txt_col, 1)

        sw = ToggleSwitch(False, self.theme_key)
        sw.toggled.connect(lambda checked, k=key, s=sw: self._on_switch_toggled(k, checked, s))
        self._switches.append(sw)
        self._switch_pairs.setdefault(key, []).append(sw)
        self._lockable_widgets.append(sw)
        row.addWidget(sw)
        return row

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------
    def _build_dashboard_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("DASHBOARD")
        title.setObjectName("PageTitle")
        lay.addWidget(title)

        sub = QLabel("Start the AI bot on Google Play Games for PC and watch it analyze & play live.")
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        # Hero status banner
        hero = self._make_card()
        hlay = QHBoxLayout(hero)
        hlay.setContentsMargins(20, 18, 20, 18)
        hcol = QVBoxLayout()
        hcol.setSpacing(4)
        self.hero_title = QLabel("The bot is ready.")
        self.hero_title.setStyleSheet("font-size: 16px; font-weight: 800;")
        hcol.addWidget(self.hero_title)
        self.hero_sub = QLabel("Configure your OpenAI-compatible API key in AI & API, open Clash of Clans, and hit Start.")
        self.hero_sub.setObjectName("CardSub")
        self.hero_sub.setWordWrap(True)
        hcol.addWidget(self.hero_sub)
        hlay.addLayout(hcol, 1)

        self.hero_action_btn = QPushButton("▶  START")
        self.hero_action_btn.setObjectName("PrimaryBtn")
        self.hero_action_btn.setMinimumWidth(165)
        self.hero_action_btn.setMinimumHeight(44)
        self.hero_action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hero_action_btn.clicked.connect(self._hero_start_or_stop)
        hlay.addWidget(self.hero_action_btn)
        lay.addWidget(hero)

        # 6 KPI stat cards (3 x 2)
        grid = QGridLayout()
        grid.setSpacing(12)

        c1, self.val_runtime, self.sub_runtime = self._make_stat_card("◷ RUNTIME", "00:00:00", "Session uptime", "#4CC2FF")
        c2, self.val_cycles, self.sub_cycles = self._make_stat_card("✦ AI CYCLES", "0", "0 ms · 0 tokens", "#FF3B5C")
        c3, self.val_actions, self.sub_actions = self._make_stat_card("⚡ ACTIONS", "0", "0 dry-run simulated", "#22D39A")
        c4, self.val_gold, self.sub_gold = self._make_stat_card("● GOLD", "—", "AI vision read", "#FFB938")
        c5, self.val_elixir, self.sub_elixir = self._make_stat_card("● ELIXIR", "—", "AI vision read", "#D57BFF")
        c6, self.val_dark, self.sub_dark = self._make_stat_card("● DARK ELIXIR", "—", "Builders free: —", "#4CC2FF")

        grid.addWidget(c1, 0, 0)
        grid.addWidget(c2, 0, 1)
        grid.addWidget(c3, 0, 2)
        grid.addWidget(c4, 1, 0)
        grid.addWidget(c5, 1, 1)
        grid.addWidget(c6, 1, 2)
        for col in range(3):
            grid.setColumnStretch(col, 1)
        lay.addLayout(grid)

        # Stars per attack strip (Clash Rekt Bot style)
        stars_card = self._make_card()
        st_lay = QVBoxLayout(stars_card)
        st_lay.setContentsMargins(18, 14, 18, 14)
        st_lay.setSpacing(10)
        st_h = QLabel("☆  Stars per attack")
        st_h.setObjectName("CardTitle")
        st_lay.addWidget(st_h)

        st_row = QHBoxLayout()
        st_row.setSpacing(10)
        self.star_labels: List[QLabel] = []
        star_specs = [
            ("☆ 0 STARS", "#A3ABCF"),
            ("☆ 1 STAR", "#FF3B5C"),
            ("☆ 2 STARS", "#4CC2FF"),
            ("☆ 3 STARS", "#FFB938"),
        ]
        for s_title, s_col in star_specs:
            box = self._make_card("SubCard")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(14, 10, 14, 10)
            bl.setSpacing(2)
            t_lbl = QLabel(s_title)
            t_lbl.setObjectName("StatLabel")
            t_lbl.setStyleSheet(f"color: {s_col};")
            bl.addWidget(t_lbl)
            v_lbl = QLabel("0")
            v_lbl.setStyleSheet("font-size: 20px; font-weight: 800;")
            bl.addWidget(v_lbl)
            self.star_labels.append(v_lbl)
            st_row.addWidget(box, 1)
        st_lay.addLayout(st_row)
        lay.addWidget(stars_card)

        # Live AI Vision Card
        vis_card = self._make_card()
        vlay = QVBoxLayout(vis_card)
        vlay.setContentsMargins(18, 16, 18, 16)
        vlay.setSpacing(10)

        vh = QLabel("✦  Live AI Vision")
        vh.setObjectName("CardTitle")
        vlay.addWidget(vh)

        vis_body = QHBoxLayout()
        vis_body.setSpacing(16)

        self.dash_preview = QLabel("No frame captured yet.\nStart the bot or run Test Capture.")
        self.dash_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dash_preview.setMinimumSize(320, 190)
        self.dash_preview.setMaximumHeight(260)
        self.dash_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.dash_preview.setStyleSheet("background-color: #080A14; border-radius: 10px; color: #6E77A3;")
        vis_body.addWidget(self.dash_preview, 3)

        info_col = QVBoxLayout()
        info_col.setSpacing(10)

        self.lbl_screen_state = QLabel("Screen: Idle")
        self.lbl_screen_state.setStyleSheet("font-size: 14px; font-weight: 700;")
        info_col.addWidget(self.lbl_screen_state)

        self.lbl_village_state = QLabel("Village: —")
        self.lbl_village_state.setObjectName("CardSub")
        info_col.addWidget(self.lbl_village_state)

        obs_box = self._make_card("SubCard")
        ob_lay = QVBoxLayout(obs_box)
        ob_lay.setContentsMargins(12, 10, 12, 10)
        ob_t = QLabel("AI OBSERVATION")
        ob_t.setObjectName("StatLabel")
        ob_lay.addWidget(ob_t)
        self.lbl_observation = QLabel("Waiting to start...")
        self.lbl_observation.setWordWrap(True)
        ob_lay.addWidget(self.lbl_observation)
        info_col.addWidget(obs_box)

        act_box = self._make_card("SubCard")
        ac_lay = QVBoxLayout(act_box)
        ac_lay.setContentsMargins(12, 10, 12, 10)
        ac_t = QLabel("LAST ACTION")
        ac_t.setObjectName("StatLabel")
        ac_lay.addWidget(ac_t)
        self.lbl_last_action = QLabel("—")
        self.lbl_last_action.setWordWrap(True)
        ac_lay.addWidget(self.lbl_last_action)
        info_col.addWidget(act_box)
        info_col.addStretch(1)

        vis_body.addLayout(info_col, 2)
        vlay.addLayout(vis_body)
        lay.addWidget(vis_card)

        # Quick switches card
        sw_card = self._make_card()
        slay = QVBoxLayout(sw_card)
        slay.setContentsMargins(18, 16, 18, 16)
        slay.setSpacing(12)

        stitle = QLabel("☀  Quick switches")
        stitle.setObjectName("CardTitle")
        slay.addWidget(stitle)
        ssub = QLabel("Everything that spends resources starts OFF. Keep Dry-Run ON to preview AI targets safely.")
        ssub.setObjectName("CardSub")
        slay.addWidget(ssub)

        sw_grid = QGridLayout()
        sw_grid.setHorizontalSpacing(28)
        sw_grid.setVerticalSpacing(12)
        quick_items = [
            ("dry_run", "Observe-Only (Dry-Run)"),
            ("collect_resources", "Collect resources"),
            ("dismiss_popups", "Dismiss popups & reloads"),
            ("claim_rewards", "Claim free rewards"),
            ("auto_attack", "Auto farming attacks"),
            ("auto_upgrade", "Auto upgrades (buildings/walls)"),
            ("builder_base", "Builder Base battles"),
            ("clan_donations", "Donate to clan requests"),
        ]
        for idx, (k, text) in enumerate(quick_items):
            r, col = divmod(idx, 2)
            sw_grid.addLayout(self._make_toggle_row(k, text), r, col)
        slay.addLayout(sw_grid)
        lay.addWidget(sw_card)
        lay.addStretch(1)
        return page

    def _build_attack_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("ATTACK & LOOT THRESHOLDS")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel("Configure farming strategy, minimum enemy loot before attacking, and early battle-end rules.")
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        # Strategy & loot card
        card = self._make_card()
        clay = QGridLayout(card)
        clay.setContentsMargins(20, 18, 20, 18)
        clay.setHorizontalSpacing(14)
        clay.setVerticalSpacing(12)
        clay.setColumnStretch(1, 1)
        clay.setColumnStretch(3, 1)

        clay.addWidget(QLabel("Attack Strategy"), 0, 0)
        self.cmb_strategy = QComboBox()
        self.cmb_strategy.addItems(ATTACK_STRATEGIES)
        self._lockable_widgets.append(self.cmb_strategy)
        clay.addWidget(self.cmb_strategy, 0, 1)

        clay.addWidget(QLabel("Loot Match Mode"), 0, 2)
        self.cmb_loot_mode = QComboBox()
        for label, _code in LOOT_MATCH_MODES:
            self.cmb_loot_mode.addItem(label, _code)
        self._lockable_widgets.append(self.cmb_loot_mode)
        clay.addWidget(self.cmb_loot_mode, 0, 3)

        clay.addWidget(QLabel("Min Gold (0 = ignore)"), 1, 0)
        self.spn_min_gold = QSpinBox()
        self.spn_min_gold.setRange(0, 5000000)
        self.spn_min_gold.setSingleStep(50000)
        self._lockable_widgets.append(self.spn_min_gold)
        clay.addWidget(self.spn_min_gold, 1, 1)

        clay.addWidget(QLabel("Min Elixir (0 = ignore)"), 1, 2)
        self.spn_min_elixir = QSpinBox()
        self.spn_min_elixir.setRange(0, 5000000)
        self.spn_min_elixir.setSingleStep(50000)
        self._lockable_widgets.append(self.spn_min_elixir)
        clay.addWidget(self.spn_min_elixir, 1, 3)

        clay.addWidget(QLabel("Min Dark Elixir (0 = ignore)"), 2, 0)
        self.spn_min_de = QSpinBox()
        self.spn_min_de.setRange(0, 50000)
        self.spn_min_de.setSingleStep(500)
        self._lockable_widgets.append(self.spn_min_de)
        clay.addWidget(self.spn_min_de, 2, 1)

        clay.addWidget(QLabel("Max Next Skips"), 2, 2)
        self.spn_max_next = QSpinBox()
        self.spn_max_next.setRange(1, 200)
        self._lockable_widgets.append(self.spn_max_next)
        clay.addWidget(self.spn_max_next, 2, 3)

        clay.addWidget(QLabel("Early End Min Damage %"), 3, 0)
        self.spn_end_pct = QSpinBox()
        self.spn_end_pct.setRange(10, 100)
        self.spn_end_pct.setSingleStep(5)
        self._lockable_widgets.append(self.spn_end_pct)
        clay.addWidget(self.spn_end_pct, 3, 1)

        lay.addWidget(card)

        # Battle toggles card
        tcard = self._make_card()
        tlay = QVBoxLayout(tcard)
        tlay.setContentsMargins(20, 18, 20, 18)
        tlay.setSpacing(12)

        tlay.addLayout(self._make_toggle_row("auto_attack", "Enable Auto Farming Attacks", "Master switch for multiplayer searching and troop deployment."))

        self.sw_prefer_dead = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_prefer_dead)
        self._lockable_widgets.append(self.sw_prefer_dead)
        tlay.addLayout(self._make_bound_toggle_row(
            self.sw_prefer_dead,
            "Prefer dead bases",
            "Prioritize bases with full outer collectors and unlit defenses.",
        ))

        self.sw_end_early = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_end_early)
        self._lockable_widgets.append(self.sw_end_early)
        tlay.addLayout(self._make_bound_toggle_row(
            self.sw_end_early,
            "End battle early (50% Loot Maxxing)",
            "Leave once target damage % is reached or loot stops increasing.",
        ))

        self.sw_hero_abilities = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_hero_abilities)
        self._lockable_widgets.append(self.sw_hero_abilities)
        tlay.addLayout(self._make_bound_toggle_row(
            self.sw_hero_abilities,
            "Activate hero abilities",
            "Let AI trigger hero abilities during pushes.",
        ))

        btn_save_atk = QPushButton("Save Attack Settings")
        btn_save_atk.setObjectName("PrimaryBtn")
        btn_save_atk.setMaximumWidth(220)
        btn_save_atk.clicked.connect(self._save_from_ui)
        tlay.addWidget(btn_save_atk)

        lay.addWidget(tcard)
        lay.addStretch(1)
        return page

    def _make_bound_toggle_row(self, sw: ToggleSwitch, label: str, hint: str = "") -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(1)
        lbl = QLabel(label)
        lbl.setStyleSheet("font-weight: 600;")
        col.addWidget(lbl)
        if hint:
            h_lbl = QLabel(hint)
            h_lbl.setObjectName("CardSub")
            col.addWidget(h_lbl)
        row.addLayout(col, 1)
        row.addWidget(sw)
        return row

    def _build_ai_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("AI & OPENAI-COMPATIBLE API")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel("Connect any OpenAI-compatible vision model (OpenAI, OpenRouter, Gemini, Groq, Ollama, LM Studio, vLLM).")
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        card = self._make_card()
        clay = QGridLayout(card)
        clay.setContentsMargins(20, 18, 20, 18)
        clay.setHorizontalSpacing(14)
        clay.setVerticalSpacing(12)
        clay.setColumnStretch(1, 1)

        clay.addWidget(QLabel("Provider Preset"), 0, 0)
        self.cmb_provider = QComboBox()
        self.cmb_provider.addItems(list(PROVIDER_PRESETS.keys()))
        self.cmb_provider.currentTextChanged.connect(self._on_provider_changed)
        self._lockable_widgets.append(self.cmb_provider)
        clay.addWidget(self.cmb_provider, 0, 1, 1, 2)

        clay.addWidget(QLabel("Base URL"), 1, 0)
        self.inp_base_url = QLineEdit()
        self.inp_base_url.setPlaceholderText("https://api.openai.com/v1")
        self._lockable_widgets.append(self.inp_base_url)
        clay.addWidget(self.inp_base_url, 1, 1, 1, 2)

        clay.addWidget(QLabel("API Key"), 2, 0)
        self.inp_api_key = QLineEdit()
        self.inp_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.inp_api_key.setPlaceholderText("sk-... (saved locally in gitignored config.local.json)")
        self._lockable_widgets.append(self.inp_api_key)
        clay.addWidget(self.inp_api_key, 2, 1)

        self.btn_toggle_key = QPushButton("Show")
        self.btn_toggle_key.setFixedWidth(78)
        self.btn_toggle_key.clicked.connect(self._toggle_key_visibility)
        clay.addWidget(self.btn_toggle_key, 2, 2)

        clay.addWidget(QLabel("Vision Model"), 3, 0)
        self.inp_model = QLineEdit()
        self.inp_model.setPlaceholderText("gpt-4o-mini / gemini-2.5-flash / qwen2.5vl:7b")
        self._lockable_widgets.append(self.inp_model)
        clay.addWidget(self.inp_model, 3, 1, 1, 2)

        # Test + Save row
        btn_row = QHBoxLayout()
        self.btn_test_api = QPushButton("⚡ Test Connection")
        self.btn_test_api.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_test_api.clicked.connect(self._test_api_connection)
        btn_row.addWidget(self.btn_test_api)

        self.btn_save_ai = QPushButton("Save Settings")
        self.btn_save_ai.setObjectName("PrimaryBtn")
        self.btn_save_ai.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_ai.clicked.connect(self._save_from_ui)
        btn_row.addWidget(self.btn_save_ai)
        btn_row.addStretch(1)
        clay.addLayout(btn_row, 4, 1, 1, 2)

        self.lbl_api_status = QLabel("")
        self.lbl_api_status.setObjectName("CardSub")
        self.lbl_api_status.setWordWrap(True)
        clay.addWidget(self.lbl_api_status, 5, 1, 1, 2)

        lay.addWidget(card)

        # Tuning card
        tune = self._make_card()
        tlay = QGridLayout(tune)
        tlay.setContentsMargins(20, 18, 20, 18)
        tlay.setSpacing(12)
        tlay.setColumnStretch(1, 1)
        tlay.setColumnStretch(3, 1)

        tlay.addWidget(QLabel("Cycle Interval (s)"), 0, 0)
        self.spn_interval = QDoubleSpinBox()
        self.spn_interval.setRange(1.0, 60.0)
        self.spn_interval.setSingleStep(0.5)
        self._lockable_widgets.append(self.spn_interval)
        tlay.addWidget(self.spn_interval, 0, 1)

        tlay.addWidget(QLabel("Max Image Width (px)"), 0, 2)
        self.spn_img_width = QSpinBox()
        self.spn_img_width.setRange(512, 1920)
        self.spn_img_width.setSingleStep(128)
        self._lockable_widgets.append(self.spn_img_width)
        tlay.addWidget(self.spn_img_width, 0, 3)

        tlay.addWidget(QLabel("Temperature"), 1, 0)
        self.spn_temp = QDoubleSpinBox()
        self.spn_temp.setRange(0.0, 1.0)
        self.spn_temp.setSingleStep(0.05)
        self._lockable_widgets.append(self.spn_temp)
        tlay.addWidget(self.spn_temp, 1, 1)

        tlay.addWidget(QLabel("Timeout (s)"), 1, 2)
        self.spn_timeout = QDoubleSpinBox()
        self.spn_timeout.setRange(5.0, 120.0)
        self.spn_timeout.setSingleStep(5.0)
        self._lockable_widgets.append(self.spn_timeout)
        tlay.addWidget(self.spn_timeout, 1, 3)

        tlay.addWidget(QLabel("Max Batch Actions / Call"), 2, 0)
        self.spn_max_batch = QSpinBox()
        self.spn_max_batch.setRange(1, 20)
        self._lockable_widgets.append(self.spn_max_batch)
        tlay.addWidget(self.spn_max_batch, 2, 1)

        tlay.addWidget(QLabel("Coordinate Grid (0.0–1.0)"), 2, 2)
        self.sw_coord_grid = ToggleSwitch(True, self.theme_key)
        self.sw_coord_grid.toggled.connect(self._on_grid_toggled)
        self._switches.append(self.sw_coord_grid)
        self._lockable_widgets.append(self.sw_coord_grid)
        tlay.addWidget(self.sw_coord_grid, 2, 3, Qt.AlignmentFlag.AlignLeft)

        tlay.addWidget(QLabel("Token-Saving Frame Diff"), 3, 0)
        self.sw_frame_diff = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_frame_diff)
        self._lockable_widgets.append(self.sw_frame_diff)
        tlay.addWidget(self.sw_frame_diff, 3, 1, Qt.AlignmentFlag.AlignLeft)

        tlay.addWidget(QLabel("Diff Threshold / Max Skips"), 3, 2)
        diff_row = QHBoxLayout()
        diff_row.setSpacing(8)
        self.spn_diff_thresh = QDoubleSpinBox()
        self.spn_diff_thresh.setRange(0.2, 15.0)
        self.spn_diff_thresh.setSingleStep(0.3)
        self._lockable_widgets.append(self.spn_diff_thresh)
        diff_row.addWidget(self.spn_diff_thresh)

        self.spn_max_skips = QSpinBox()
        self.spn_max_skips.setRange(1, 30)
        self._lockable_widgets.append(self.spn_max_skips)
        diff_row.addWidget(self.spn_max_skips)
        tlay.addLayout(diff_row, 3, 3)

        tlay.addWidget(QLabel("Input Cost ($ / 1M tok)"), 4, 0)
        self.spn_in_cost = QDoubleSpinBox()
        self.spn_in_cost.setRange(0.0, 100.0)
        self.spn_in_cost.setDecimals(3)
        self.spn_in_cost.setSingleStep(0.05)
        self._lockable_widgets.append(self.spn_in_cost)
        tlay.addWidget(self.spn_in_cost, 4, 1)

        tlay.addWidget(QLabel("Output Cost ($ / 1M tok)"), 4, 2)
        self.spn_out_cost = QDoubleSpinBox()
        self.spn_out_cost.setRange(0.0, 200.0)
        self.spn_out_cost.setDecimals(3)
        self.spn_out_cost.setSingleStep(0.10)
        self._lockable_widgets.append(self.spn_out_cost)
        tlay.addWidget(self.spn_out_cost, 4, 3)

        tlay.addWidget(QLabel("Custom AI Strategy Instructions"), 5, 0, 1, 4)
        self.txt_prompt = QPlainTextEdit()
        self.txt_prompt.setMinimumHeight(96)
        self._lockable_widgets.append(self.txt_prompt)
        tlay.addWidget(self.txt_prompt, 6, 0, 1, 4)

        lay.addWidget(tune)
        lay.addStretch(1)
        return page

    def _build_memory_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("SELF-LEARNING MEMORY")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel(
            "Learns from past attacks (Strategy × Town Hall performance), verified UI coordinates, "
            "and AI self-reflection lessons — injected automatically into future prompts."
        )
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        # Settings card
        scard = self._make_card()
        slay = QGridLayout(scard)
        slay.setContentsMargins(20, 18, 20, 18)
        slay.setSpacing(12)
        slay.setColumnStretch(1, 1)
        slay.setColumnStretch(3, 1)

        slay.addWidget(QLabel("Enable Self-Learning Memory"), 0, 0)
        self.sw_mem_enabled = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_mem_enabled)
        self._lockable_widgets.append(self.sw_mem_enabled)
        slay.addWidget(self.sw_mem_enabled, 0, 1, Qt.AlignmentFlag.AlignLeft)

        slay.addWidget(QLabel("AI Self-Reflection (text-only)"), 0, 2)
        self.sw_mem_reflect = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_mem_reflect)
        self._lockable_widgets.append(self.sw_mem_reflect)
        slay.addWidget(self.sw_mem_reflect, 0, 3, Qt.AlignmentFlag.AlignLeft)

        slay.addWidget(QLabel("Auto-Skip Weak Town Halls"), 1, 0)
        self.sw_mem_skip_th = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_mem_skip_th)
        self._lockable_widgets.append(self.sw_mem_skip_th)
        slay.addWidget(self.sw_mem_skip_th, 1, 1, Qt.AlignmentFlag.AlignLeft)

        slay.addWidget(QLabel("Max Lessons in Prompt"), 1, 2)
        self.spn_mem_max_lessons = QSpinBox()
        self.spn_mem_max_lessons.setRange(1, 25)
        self._lockable_widgets.append(self.spn_mem_max_lessons)
        slay.addWidget(self.spn_mem_max_lessons, 1, 3)

        slay.addWidget(QLabel("Min Attacks Before Skip TH"), 2, 0)
        self.spn_mem_min_samples = QSpinBox()
        self.spn_mem_min_samples.setRange(1, 30)
        self._lockable_widgets.append(self.spn_mem_min_samples)
        slay.addWidget(self.spn_mem_min_samples, 2, 1)

        slay.addWidget(QLabel("Min Avg Stars to Keep TH"), 2, 2)
        self.spn_mem_min_stars = QDoubleSpinBox()
        self.spn_mem_min_stars.setRange(0.2, 3.0)
        self.spn_mem_min_stars.setSingleStep(0.2)
        self._lockable_widgets.append(self.spn_mem_min_stars)
        slay.addWidget(self.spn_mem_min_stars, 2, 3)

        mbtn_row = QHBoxLayout()
        btn_save_mem = QPushButton("Save Memory Settings")
        btn_save_mem.setObjectName("PrimaryBtn")
        btn_save_mem.clicked.connect(self._save_from_ui)
        mbtn_row.addWidget(btn_save_mem)

        btn_refresh_mem = QPushButton("↻ Refresh Memory")
        btn_refresh_mem.clicked.connect(self._refresh_memory_view)
        mbtn_row.addWidget(btn_refresh_mem)

        btn_clear_mem = QPushButton("Clear All Memory")
        btn_clear_mem.setObjectName("DangerBtn")
        btn_clear_mem.clicked.connect(self._clear_memory_confirmed)
        mbtn_row.addWidget(btn_clear_mem)
        mbtn_row.addStretch(1)
        slay.addLayout(mbtn_row, 3, 0, 1, 4)
        lay.addWidget(scard)

        # Teach manual lesson card
        tcard = self._make_card()
        tlay = QHBoxLayout(tcard)
        tlay.setContentsMargins(18, 14, 18, 14)
        tlay.setSpacing(10)

        self.cmb_lesson_cat = QComboBox()
        self.cmb_lesson_cat.addItems(["attack", "village", "ui", "recovery"])
        self.cmb_lesson_cat.setFixedWidth(110)
        tlay.addWidget(self.cmb_lesson_cat)

        self.inp_manual_lesson = QLineEdit()
        self.inp_manual_lesson.setPlaceholderText("Teach the bot a permanent rule (e.g. 'Always deploy Warden behind Dragons on air mode')...")
        tlay.addWidget(self.inp_manual_lesson, 1)

        btn_add_lesson = QPushButton("+ Add Lesson")
        btn_add_lesson.setObjectName("PrimaryBtn")
        btn_add_lesson.clicked.connect(self._add_manual_lesson)
        tlay.addWidget(btn_add_lesson)
        lay.addWidget(tcard)

        # Live memory inspector card
        vcard = self._make_card()
        vlay = QVBoxLayout(vcard)
        vlay.setContentsMargins(18, 16, 18, 16)
        vlay.setSpacing(10)

        vh = QLabel("✦  Learned Attack Stats, Landmarks & Lessons")
        vh.setObjectName("CardTitle")
        vlay.addWidget(vh)

        self.txt_memory_view = QPlainTextEdit()
        self.txt_memory_view.setObjectName("LogView")
        self.txt_memory_view.setReadOnly(True)
        self.txt_memory_view.setMinimumHeight(260)
        vlay.addWidget(self.txt_memory_view)

        lay.addWidget(vcard)
        lay.addStretch(1)
        return page

    def _build_automation_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("AUTOMATION & SAFETY")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel("Control exactly what actions the AI model is permitted to perform in your village.")
        sub.setObjectName("PageSubtitle")
        lay.addWidget(sub)

        card = self._make_card()
        clay = QVBoxLayout(card)
        clay.setContentsMargins(20, 18, 20, 18)
        clay.setSpacing(12)

        items = [
            ("dry_run", "Observe-Only (Dry-Run)", "AI reads the screen and draws target crosshairs without clicking."),
            ("collect_resources", "Collect resources", "Empty gold mines, elixir collectors, dark elixir drills, and loot cart."),
            ("dismiss_popups", "Dismiss popups & reloads", "Close idle prompts, news dialogs, and reload notices."),
            ("claim_rewards", "Claim free rewards", "Claim unlocked free event/season rewards (never spends gems)."),
            ("auto_attack", "Auto farming attacks", "Search for multiplayer bases and deploy troops."),
            ("auto_upgrade", "Auto upgrades", "Upgrade suggested buildings or walls with gold/elixir."),
            ("builder_base", "Builder Base", "Switch to Builder Base to collect resources or battle."),
            ("clan_donations", "Clan requests & donations", "Open clan chat to donate or request troops."),
            ("auto_zoom_out", "Auto zoom-out on start", "Scroll mouse wheel out at startup so the full village is visible."),
            ("human_mouse", "Human-like curved mouse movement", "Use smooth Bezier arcs and subtle pixel jitter instead of instant cursor jumps."),
            ("pause_on_user_mouse", "Pause on user mouse move", "Automatically yield control when you move your mouse until idle."),
            ("focus_before_click", "Focus window before clicking", "Bring Google Play Games window to foreground before mouse input."),
            ("corner_failsafe", "Top-left corner failsafe", "Immediately stop the bot if you move your mouse to (0, 0)."),
        ]
        for key, label, hint in items:
            clay.addLayout(self._make_toggle_row(key, label, hint))

        lay.addWidget(card)

        limits = self._make_card()
        llay = QGridLayout(limits)
        llay.setContentsMargins(20, 18, 20, 18)
        llay.setSpacing(12)
        llay.setColumnStretch(1, 1)
        llay.setColumnStretch(3, 1)

        llay.addWidget(QLabel("Post-Action Delay (s)"), 0, 0)
        self.spn_action_delay = QDoubleSpinBox()
        self.spn_action_delay.setRange(0.1, 5.0)
        self.spn_action_delay.setSingleStep(0.1)
        self._lockable_widgets.append(self.spn_action_delay)
        llay.addWidget(self.spn_action_delay, 0, 1)

        llay.addWidget(QLabel("Max Actions / Session (0 = unlimited)"), 0, 2)
        self.spn_max_actions = QSpinBox()
        self.spn_max_actions.setRange(0, 10000)
        self._lockable_widgets.append(self.spn_max_actions)
        llay.addWidget(self.spn_max_actions, 0, 3)

        llay.addWidget(QLabel("Stuck-Loop Recovery Watchdog"), 1, 0)
        self.sw_stuck_recovery = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_stuck_recovery)
        self._lockable_widgets.append(self.sw_stuck_recovery)
        llay.addWidget(self.sw_stuck_recovery, 1, 1, Qt.AlignmentFlag.AlignLeft)

        llay.addWidget(QLabel("Stuck Repeat Trigger (clicks)"), 1, 2)
        self.spn_stuck_repeats = QSpinBox()
        self.spn_stuck_repeats.setRange(2, 10)
        self._lockable_widgets.append(self.spn_stuck_repeats)
        llay.addWidget(self.spn_stuck_repeats, 1, 3)

        llay.addWidget(QLabel("Click Jitter (px)"), 2, 0)
        self.spn_jitter_px = QSpinBox()
        self.spn_jitter_px.setRange(0, 15)
        self._lockable_widgets.append(self.spn_jitter_px)
        llay.addWidget(self.spn_jitter_px, 2, 1)

        llay.addWidget(QLabel("User Mouse Idle Resume (s)"), 2, 2)
        self.spn_user_idle = QSpinBox()
        self.spn_user_idle.setRange(2, 60)
        self._lockable_widgets.append(self.spn_user_idle)
        llay.addWidget(self.spn_user_idle, 2, 3)

        save_btn = QPushButton("Save Automation Settings")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.clicked.connect(self._save_from_ui)
        llay.addWidget(save_btn, 3, 0, 1, 2)

        lay.addWidget(limits)
        lay.addStretch(1)
        return page

    def _build_schedule_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("BREAK SCHEDULER")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel("Take human-like periodic breaks, restrict active hours, or auto-stop after a session duration.")
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        bcard = self._make_card()
        blay = QGridLayout(bcard)
        blay.setContentsMargins(20, 18, 20, 18)
        blay.setSpacing(12)
        blay.setColumnStretch(1, 1)
        blay.setColumnStretch(3, 1)

        blay.addWidget(QLabel("Enable Periodic Breaks"), 0, 0)
        self.sw_breaks_enabled = ToggleSwitch(False, self.theme_key)
        self._switches.append(self.sw_breaks_enabled)
        self._lockable_widgets.append(self.sw_breaks_enabled)
        blay.addWidget(self.sw_breaks_enabled, 0, 1, Qt.AlignmentFlag.AlignLeft)

        blay.addWidget(QLabel("Random Break Jitter (%)"), 0, 2)
        self.spn_break_jitter = QSpinBox()
        self.spn_break_jitter.setRange(0, 50)
        self._lockable_widgets.append(self.spn_break_jitter)
        blay.addWidget(self.spn_break_jitter, 0, 3)

        blay.addWidget(QLabel("Play Duration (minutes)"), 1, 0)
        self.spn_work_min = QSpinBox()
        self.spn_work_min.setRange(5, 360)
        self._lockable_widgets.append(self.spn_work_min)
        blay.addWidget(self.spn_work_min, 1, 1)

        blay.addWidget(QLabel("Break Duration (minutes)"), 1, 2)
        self.spn_break_min = QSpinBox()
        self.spn_break_min.setRange(1, 120)
        self._lockable_widgets.append(self.spn_break_min)
        blay.addWidget(self.spn_break_min, 1, 3)
        lay.addWidget(bcard)

        hcard = self._make_card()
        hlay = QGridLayout(hcard)
        hlay.setContentsMargins(20, 18, 20, 18)
        hlay.setSpacing(12)
        hlay.setColumnStretch(1, 1)
        hlay.setColumnStretch(3, 1)

        hlay.addWidget(QLabel("Restrict Active Hours"), 0, 0)
        self.sw_active_hours = ToggleSwitch(False, self.theme_key)
        self._switches.append(self.sw_active_hours)
        self._lockable_widgets.append(self.sw_active_hours)
        hlay.addWidget(self.sw_active_hours, 0, 1, Qt.AlignmentFlag.AlignLeft)

        hlay.addWidget(QLabel("Auto-Stop After (min, 0=off)"), 0, 2)
        self.spn_stop_after = QSpinBox()
        self.spn_stop_after.setRange(0, 1440)
        self._lockable_widgets.append(self.spn_stop_after)
        hlay.addWidget(self.spn_stop_after, 0, 3)

        hlay.addWidget(QLabel("Active Start Hour (0–23)"), 1, 0)
        self.spn_start_hour = QSpinBox()
        self.spn_start_hour.setRange(0, 23)
        self._lockable_widgets.append(self.spn_start_hour)
        hlay.addWidget(self.spn_start_hour, 1, 1)

        hlay.addWidget(QLabel("Active End Hour (0–23)"), 1, 2)
        self.spn_end_hour = QSpinBox()
        self.spn_end_hour.setRange(0, 23)
        self._lockable_widgets.append(self.spn_end_hour)
        hlay.addWidget(self.spn_end_hour, 1, 3)

        save_sched = QPushButton("Save Schedule Settings")
        save_sched.setObjectName("PrimaryBtn")
        save_sched.clicked.connect(self._save_from_ui)
        hlay.addWidget(save_sched, 2, 0, 1, 2)

        lay.addWidget(hcard)
        lay.addStretch(1)
        return page

    def _build_discord_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("DISCORD NOTIFICATIONS & REMOTE CONTROL")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel(
            "Send live event embeds & screenshots via Discord Webhook, and control the bot remotely from a Discord channel using a Bot Token."
        )
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        # Card 1: Webhook & event notifications
        wcard = self._make_card()
        wlay = QGridLayout(wcard)
        wlay.setContentsMargins(20, 18, 20, 18)
        wlay.setHorizontalSpacing(14)
        wlay.setVerticalSpacing(12)
        wlay.setColumnStretch(1, 1)

        wlay.addWidget(QLabel("Enable Event Notifications"), 0, 0)
        self.sw_discord_enabled = ToggleSwitch(False, self.theme_key)
        self._switches.append(self.sw_discord_enabled)
        wlay.addWidget(self.sw_discord_enabled, 0, 1, Qt.AlignmentFlag.AlignLeft)

        wlay.addWidget(QLabel("Webhook URL"), 1, 0)
        self.inp_discord_webhook = QLineEdit()
        self.inp_discord_webhook.setEchoMode(QLineEdit.EchoMode.Password)
        self.inp_discord_webhook.setPlaceholderText("https://discord.com/api/webhooks/... (saved in config.local.json)")
        wlay.addWidget(self.inp_discord_webhook, 1, 1)

        self.btn_toggle_wh = QPushButton("Show")
        self.btn_toggle_wh.setFixedWidth(78)
        self.btn_toggle_wh.clicked.connect(
            lambda: self._toggle_secret_field(self.inp_discord_webhook, self.btn_toggle_wh)
        )
        wlay.addWidget(self.btn_toggle_wh, 1, 2)

        wbtn_row = QHBoxLayout()
        self.btn_test_webhook = QPushButton("🔔 Send Test Notification")
        self.btn_test_webhook.clicked.connect(self._test_discord_webhook)
        wbtn_row.addWidget(self.btn_test_webhook)

        btn_save_disc = QPushButton("Save Discord Settings")
        btn_save_disc.setObjectName("PrimaryBtn")
        btn_save_disc.clicked.connect(self._save_discord_settings)
        wbtn_row.addWidget(btn_save_disc)
        wbtn_row.addStretch(1)
        wlay.addLayout(wbtn_row, 2, 1, 1, 2)

        self.lbl_discord_status = QLabel("")
        self.lbl_discord_status.setObjectName("CardSub")
        self.lbl_discord_status.setWordWrap(True)
        wlay.addWidget(self.lbl_discord_status, 3, 1, 1, 2)
        lay.addWidget(wcard)

        # Card 2: Event notification switches
        ecard = self._make_card()
        elay = QGridLayout(ecard)
        elay.setContentsMargins(20, 18, 20, 18)
        elay.setHorizontalSpacing(24)
        elay.setVerticalSpacing(12)
        elay.setColumnStretch(0, 1)
        elay.setColumnStretch(1, 1)

        self.sw_disc_start_stop = ToggleSwitch(True, self.theme_key)
        self.sw_disc_battles = ToggleSwitch(True, self.theme_key)
        self.sw_disc_errors = ToggleSwitch(True, self.theme_key)
        self.sw_disc_breaks = ToggleSwitch(True, self.theme_key)
        self.sw_disc_shots = ToggleSwitch(True, self.theme_key)
        for sw in (
            self.sw_disc_start_stop,
            self.sw_disc_battles,
            self.sw_disc_errors,
            self.sw_disc_breaks,
            self.sw_disc_shots,
        ):
            self._switches.append(sw)

        elay.addLayout(self._make_bound_toggle_row(self.sw_disc_start_stop, "Notify on Start / Stop"), 0, 0)
        elay.addLayout(self._make_bound_toggle_row(self.sw_disc_battles, "Notify on Battles & Stars"), 0, 1)
        elay.addLayout(self._make_bound_toggle_row(self.sw_disc_errors, "Notify on Errors / Recovery / Failsafe"), 1, 0)
        elay.addLayout(self._make_bound_toggle_row(self.sw_disc_breaks, "Notify on Scheduled Breaks"), 1, 1)
        elay.addLayout(self._make_bound_toggle_row(self.sw_disc_shots, "Attach Live Screenshots"), 2, 0)

        sum_row = QHBoxLayout()
        sum_row.addWidget(QLabel("Periodic Summary (min, 0=off)"))
        self.spn_disc_summary = QSpinBox()
        self.spn_disc_summary.setRange(0, 720)
        self.spn_disc_summary.setSingleStep(5)
        sum_row.addWidget(self.spn_disc_summary)
        elay.addLayout(sum_row, 2, 1)
        lay.addWidget(ecard)

        # Card 3: Two-Way Remote Control Bot
        rcard = self._make_card()
        rlay = QGridLayout(rcard)
        rlay.setContentsMargins(20, 18, 20, 18)
        rlay.setHorizontalSpacing(14)
        rlay.setVerticalSpacing(12)
        rlay.setColumnStretch(1, 1)

        rlay.addWidget(QLabel("Enable Remote Control Bot"), 0, 0)
        self.sw_disc_remote = ToggleSwitch(False, self.theme_key)
        self._switches.append(self.sw_disc_remote)
        rlay.addWidget(self.sw_disc_remote, 0, 1, Qt.AlignmentFlag.AlignLeft)

        rlay.addWidget(QLabel("Discord Bot Token"), 1, 0)
        self.inp_disc_token = QLineEdit()
        self.inp_disc_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.inp_disc_token.setPlaceholderText("Bot token (needs Read Messages, Message Content, Send Messages)")
        rlay.addWidget(self.inp_disc_token, 1, 1)

        self.btn_toggle_tok = QPushButton("Show")
        self.btn_toggle_tok.setFixedWidth(78)
        self.btn_toggle_tok.clicked.connect(
            lambda: self._toggle_secret_field(self.inp_disc_token, self.btn_toggle_tok)
        )
        rlay.addWidget(self.btn_toggle_tok, 1, 2)

        rlay.addWidget(QLabel("Channel ID"), 2, 0)
        self.inp_disc_channel = QLineEdit()
        self.inp_disc_channel.setPlaceholderText("Right-click channel in Discord -> Copy Channel ID")
        rlay.addWidget(self.inp_disc_channel, 2, 1, 1, 2)

        rlay.addWidget(QLabel("Allowed User IDs (optional)"), 3, 0)
        self.inp_disc_users = QLineEdit()
        self.inp_disc_users.setPlaceholderText("Comma-separated Discord User IDs allowed to control the bot")
        rlay.addWidget(self.inp_disc_users, 3, 1, 1, 2)

        rlay.addWidget(QLabel("Prefix / Poll (s)"), 4, 0)
        pr_row = QHBoxLayout()
        self.inp_disc_prefix = QLineEdit()
        self.inp_disc_prefix.setMaximumWidth(80)
        self.inp_disc_prefix.setPlaceholderText("!")
        pr_row.addWidget(self.inp_disc_prefix)
        self.spn_disc_poll = QDoubleSpinBox()
        self.spn_disc_poll.setRange(2.0, 30.0)
        self.spn_disc_poll.setSingleStep(1.0)
        pr_row.addWidget(self.spn_disc_poll)
        self.btn_test_bot = QPushButton("⚡ Test Bot Connection")
        self.btn_test_bot.clicked.connect(self._test_discord_bot)
        pr_row.addWidget(self.btn_test_bot)
        pr_row.addStretch(1)
        rlay.addLayout(pr_row, 4, 1, 1, 2)

        cmd_help = QLabel(
            "Commands:  !status  ·  !screen  ·  !memory  ·  !start  ·  !pause  ·  !stop  ·  !dryrun on|off  ·  !zoom  ·  !logs [n]  ·  !help"
        )
        cmd_help.setObjectName("CardSub")
        cmd_help.setWordWrap(True)
        rlay.addWidget(cmd_help, 5, 0, 1, 3)

        lay.addWidget(rcard)
        lay.addStretch(1)
        return page

    def _build_gpg_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("GOOGLE PLAY GAMES ON PC")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel("Direct Windows capture for Clash of Clans on Google Play Games — no Android emulator or ADB needed.")
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        card = self._make_card()
        clay = QGridLayout(card)
        clay.setContentsMargins(20, 18, 20, 18)
        clay.setSpacing(12)
        clay.setColumnStretch(1, 1)

        clay.addWidget(QLabel("Game Window Title"), 0, 0)
        self.inp_window_title = QLineEdit()
        self.inp_window_title.setPlaceholderText("Clash of Clans")
        self._lockable_widgets.append(self.inp_window_title)
        clay.addWidget(self.inp_window_title, 0, 1)

        clay.addWidget(QLabel("Expected Village Name"), 1, 0)
        self.inp_village_name = QLineEdit()
        self.inp_village_name.setPlaceholderText("-DEAN-")
        self._lockable_widgets.append(self.inp_village_name)
        clay.addWidget(self.inp_village_name, 1, 1)

        row = QHBoxLayout()
        btn_detect = QPushButton("🔍 Detect Window")
        btn_detect.clicked.connect(self._detect_gpg_window)
        row.addWidget(btn_detect)

        btn_cap = QPushButton("📸 Test Screen Capture")
        btn_cap.setObjectName("PrimaryBtn")
        btn_cap.clicked.connect(self._test_gpg_capture)
        row.addWidget(btn_cap)

        btn_zoom = QPushButton("🔎 Zoom Out Now")
        btn_zoom.clicked.connect(self._zoom_out_gpg)
        row.addWidget(btn_zoom)

        btn_save = QPushButton("Save")
        btn_save.clicked.connect(self._save_from_ui)
        row.addWidget(btn_save)
        row.addStretch(1)
        clay.addLayout(row, 2, 1)

        self.lbl_gpg_status = QLabel("Click 'Detect Window' or 'Test Screen Capture' while Clash of Clans is open.")
        self.lbl_gpg_status.setObjectName("CardSub")
        self.lbl_gpg_status.setWordWrap(True)
        clay.addWidget(self.lbl_gpg_status, 3, 0, 1, 2)

        lay.addWidget(card)

        prev_card = self._make_card()
        play = QVBoxLayout(prev_card)
        play.setContentsMargins(18, 16, 18, 16)
        play.addWidget(QLabel("Capture Preview"))
        self.gpg_preview = QLabel("No screenshot captured yet.")
        self.gpg_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gpg_preview.setMinimumHeight(300)
        self.gpg_preview.setStyleSheet("background-color: #080A14; border-radius: 10px; color: #6E77A3;")
        play.addWidget(self.gpg_preview)
        lay.addWidget(prev_card)
        lay.addStretch(1)
        return page

    def _build_logs_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(12)

        title = QLabel("LOGS")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel("Everything the AI bot sees and does, live. Each session is also saved to the logs folder.")
        sub.setObjectName("PageSubtitle")
        lay.addWidget(sub)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.cmb_log_filter = QComboBox()
        self.cmb_log_filter.addItems(["All logs", "Important only", "AI decisions", "Actions only"])
        self.cmb_log_filter.setFixedWidth(160)
        self.cmb_log_filter.currentIndexChanged.connect(self._refresh_log_view)
        bar.addWidget(self.cmb_log_filter)

        self.inp_log_search = QLineEdit()
        self.inp_log_search.setPlaceholderText("Search the log...")
        self.inp_log_search.textChanged.connect(self._refresh_log_view)
        bar.addWidget(self.inp_log_search, 1)

        btn_copy = QPushButton("Copy")
        btn_copy.clicked.connect(self._copy_logs)
        bar.addWidget(btn_copy)

        btn_clear = QPushButton("Clear")
        btn_clear.clicked.connect(self._clear_logs)
        bar.addWidget(btn_clear)

        btn_open = QPushButton("Open log folder")
        btn_open.clicked.connect(self._open_log_folder)
        bar.addWidget(btn_open)
        lay.addLayout(bar)

        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)
        lay.addWidget(self.log_view, 1)
        return page

    def _build_appearance_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 22, 28, 28)
        lay.setSpacing(16)

        title = QLabel("APPEARANCE & BACKUP")
        title.setObjectName("PageTitle")
        lay.addWidget(title)
        sub = QLabel("Switch themes and export or import your bot settings to back up or move between PCs.")
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        card = self._make_card()
        row = QHBoxLayout(card)
        row.setContentsMargins(20, 20, 20, 20)
        row.setSpacing(14)

        for key in ("night", "day", "contrast"):
            scheme = SCHEMES[key]
            btn = QPushButton(f"{scheme['name']}\n({key.title()})")
            btn.setMinimumHeight(80)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, k=key: self._select_theme(k))
            row.addWidget(btn)

        lay.addWidget(card)

        # Settings Export & Import card
        bcard = self._make_card()
        blay = QVBoxLayout(bcard)
        blay.setContentsMargins(20, 18, 20, 18)
        blay.setSpacing(12)

        bt = QLabel("⇄  Export & Import Settings")
        bt.setObjectName("CardTitle")
        blay.addWidget(bt)
        bs = QLabel(
            "Export your Attack, AI, Automation, Schedule, and Discord settings to a JSON file. "
            "Secrets are stripped by default so exports are safe to share; importing a redacted file keeps your existing keys."
        )
        bs.setObjectName("CardSub")
        bs.setWordWrap(True)
        blay.addWidget(bs)

        self.sw_export_secrets = ToggleSwitch(False, self.theme_key)
        self._switches.append(self.sw_export_secrets)
        blay.addLayout(
            self._make_bound_toggle_row(
                self.sw_export_secrets,
                "Include API Key & Discord Secrets in export",
                "Turn ON only for your own private backups — keep OFF when sharing settings.",
            )
        )

        self.sw_export_memory = ToggleSwitch(True, self.theme_key)
        self._switches.append(self.sw_export_memory)
        blay.addLayout(
            self._make_bound_toggle_row(
                self.sw_export_memory,
                "Include Self-Learning Memory (lessons & landmarks)",
                "Bundles your learned lessons and verified UI landmarks with the exported JSON.",
            )
        )

        act_row = QHBoxLayout()
        act_row.setSpacing(10)
        btn_export = QPushButton("⬆  Export Settings (.json)")
        btn_export.setObjectName("PrimaryBtn")
        btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_export.clicked.connect(self._export_settings_dialog)
        act_row.addWidget(btn_export)

        btn_import = QPushButton("⬇  Import Settings (.json)")
        btn_import.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_import.clicked.connect(self._import_settings_dialog)
        self._lockable_widgets.append(btn_import)
        act_row.addWidget(btn_import)
        act_row.addStretch(1)
        blay.addLayout(act_row)

        self.lbl_backup_status = QLabel("")
        self.lbl_backup_status.setObjectName("CardSub")
        self.lbl_backup_status.setWordWrap(True)
        blay.addWidget(self.lbl_backup_status)

        lay.addWidget(bcard)
        lay.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # State & Config Binding
    # ------------------------------------------------------------------
    def _switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == index)
        if index == 3:
            self._refresh_memory_view()

    def _apply_theme(self, key: str) -> None:
        self.theme_key = key if key in SCHEMES else "night"
        self.setStyleSheet(build_stylesheet(self.theme_key))
        for sw in self._switches:
            sw.set_scheme(self.theme_key)
        self._update_status_pill(self.engine.is_running, self.engine.is_paused)

    def _select_theme(self, key: str) -> None:
        self.cfg["theme"] = key
        self._apply_theme(key)
        save_config(self.cfg)

    def _export_settings_dialog(self) -> None:
        cfg = self._collect_cfg_from_ui()
        default_name = f"coc_bot_settings_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export COC AI Bot Settings",
            default_name,
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        include_secrets = bool(self.sw_export_secrets.isChecked())
        memory_bundle = None
        if self.sw_export_memory.isChecked():
            memory_bundle = {
                "lessons": self.engine.memory.get_lessons(),
                "village_map": self.engine.memory.get_village_map(),
            }
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        try:
            export_settings_file(
                path,
                cfg,
                include_secrets=include_secrets,
                memory_bundle=memory_bundle,
            )
            sec_note = "including secrets" if include_secrets else "secrets stripped"
            mem_note = " + memory" if memory_bundle is not None else ""
            msg = f"Exported settings ({sec_note}{mem_note}) to {path}"
            self.lbl_backup_status.setStyleSheet(f"color: {c['success']}; font-weight: 600;")
            self.lbl_backup_status.setText(msg)
            self._on_log("INFO", f"{time.strftime('%H:%M:%S')} [INFO] {msg}")
        except Exception as exc:
            self.lbl_backup_status.setStyleSheet(f"color: {c['danger']}; font-weight: 600;")
            self.lbl_backup_status.setText(f"Export failed: {exc}")

    def _import_settings_dialog(self) -> None:
        if self.engine.is_running:
            QMessageBox.warning(self, "Bot Running", "Stop the bot before importing settings.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import COC AI Bot Settings",
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        try:
            merged, mem_bundle = import_settings_file(path, self._collect_cfg_from_ui())
            self.cfg = merged
            save_config(self.cfg)
            self.engine.update_config(self.cfg)
            self._load_cfg_into_ui()
            self._apply_theme(self.cfg.get("theme", "night"))
            self._sync_discord_remote()

            mem_restored = 0
            if isinstance(mem_bundle, dict):
                for lesson in mem_bundle.get("lessons", []) or []:
                    if isinstance(lesson, dict) and lesson.get("text"):
                        self.engine.memory.add_lesson(
                            str(lesson.get("category", "general")),
                            str(lesson.get("text", "")),
                            source=str(lesson.get("source", "imported")),
                        )
                        mem_restored += 1
                vmap = mem_bundle.get("village_map")
                if isinstance(vmap, dict):
                    for lm in (vmap.get("landmarks") or {}).values():
                        if isinstance(lm, dict) and lm.get("label"):
                            self.engine.memory.record_landmark_success(
                                str(lm.get("screen", "home_village")),
                                str(lm.get("label", "")),
                                float(lm.get("x", 0.5)),
                                float(lm.get("y", 0.5)),
                            )
                self._refresh_memory_view()

            mem_txt = f" (+ {mem_restored} learned lessons)" if mem_restored else ""
            msg = f"Imported settings{mem_txt} from {path}"
            self.lbl_backup_status.setStyleSheet(f"color: {c['success']}; font-weight: 600;")
            self.lbl_backup_status.setText(msg)
            self._on_log("INFO", f"{time.strftime('%H:%M:%S')} [INFO] {msg}")
        except Exception as exc:
            self.lbl_backup_status.setStyleSheet(f"color: {c['danger']}; font-weight: 600;")
            self.lbl_backup_status.setText(f"Import failed: {exc}")
            QMessageBox.critical(self, "Import Failed", f"Could not import settings:\n{exc}")

    def _load_cfg_into_ui(self) -> None:
        ai = self.cfg.get("ai", {})
        atk = self.cfg.get("attack", {})
        rec = self.cfg.get("recovery", {})
        sched = self.cfg.get("schedule", {})
        disc = self.cfg.get("discord", {})
        mem = self.cfg.get("memory", {})
        auto = self.cfg.get("automation", {})

        provider = ai.get("provider", "OpenAI")
        idx = self.cmb_provider.findText(provider)
        self.cmb_provider.blockSignals(True)
        self.cmb_provider.setCurrentIndex(idx if idx >= 0 else 0)
        self.cmb_provider.blockSignals(False)

        self.inp_base_url.setText(ai.get("base_url", "https://api.openai.com/v1"))
        self.inp_api_key.setText(ai.get("api_key", ""))
        self.inp_model.setText(ai.get("model", "gpt-4o-mini"))
        self.spn_interval.setValue(float(ai.get("cycle_interval_sec", 4.0)))
        self.spn_img_width.setValue(int(ai.get("image_max_width", 1280)))
        self.spn_temp.setValue(float(ai.get("temperature", 0.2)))
        self.spn_timeout.setValue(float(ai.get("timeout_sec", 30.0)))
        self.spn_max_batch.setValue(int(ai.get("max_batch_actions", 8)))
        self.sw_coord_grid.blockSignals(True)
        self.sw_coord_grid.setChecked(bool(ai.get("coordinate_grid", True)))
        self.sw_coord_grid.blockSignals(False)
        self.sw_frame_diff.setChecked(bool(ai.get("skip_unchanged_frames", True)))
        self.spn_diff_thresh.setValue(float(ai.get("frame_diff_threshold", 1.5)))
        self.spn_max_skips.setValue(int(ai.get("max_skipped_cycles", 5)))
        self.spn_in_cost.setValue(float(ai.get("input_cost_per_1m", 0.15)))
        self.spn_out_cost.setValue(float(ai.get("output_cost_per_1m", 0.60)))
        self.txt_prompt.setPlainText(ai.get("custom_instructions", ""))

        # Attack settings
        s_idx = self.cmb_strategy.findText(atk.get("strategy", "50% Loot Maxxing"))
        self.cmb_strategy.setCurrentIndex(s_idx if s_idx >= 0 else 0)
        m_idx = self.cmb_loot_mode.findData(atk.get("loot_match_mode", "either"))
        self.cmb_loot_mode.setCurrentIndex(m_idx if m_idx >= 0 else 0)
        self.spn_min_gold.setValue(int(atk.get("min_gold", 300000)))
        self.spn_min_elixir.setValue(int(atk.get("min_elixir", 300000)))
        self.spn_min_de.setValue(int(atk.get("min_dark_elixir", 2000)))
        self.spn_max_next.setValue(int(atk.get("max_next_skips", 25)))
        self.spn_end_pct.setValue(int(atk.get("end_battle_min_percent", 50)))
        self.sw_prefer_dead.setChecked(bool(atk.get("prefer_dead_bases", True)))
        self.sw_end_early.setChecked(bool(atk.get("end_battle_early", True)))
        self.sw_hero_abilities.setChecked(bool(atk.get("use_hero_abilities", True)))

        # Recovery settings
        self.sw_stuck_recovery.setChecked(bool(rec.get("stuck_detection", True)))
        self.spn_stuck_repeats.setValue(int(rec.get("stuck_max_repeats", 3)))

        # Schedule settings
        self.sw_breaks_enabled.setChecked(bool(sched.get("breaks_enabled", False)))
        self.spn_work_min.setValue(int(sched.get("work_minutes", 45)))
        self.spn_break_min.setValue(int(sched.get("break_minutes", 10)))
        self.spn_break_jitter.setValue(int(sched.get("break_jitter_pct", 15)))
        self.sw_active_hours.setChecked(bool(sched.get("active_hours_enabled", False)))
        self.spn_start_hour.setValue(int(sched.get("active_start_hour", 8)))
        self.spn_end_hour.setValue(int(sched.get("active_end_hour", 23)))
        self.spn_stop_after.setValue(int(sched.get("stop_after_minutes", 0)))

        # Discord settings
        self.sw_discord_enabled.setChecked(bool(disc.get("enabled", False)))
        self.inp_discord_webhook.setText(str(disc.get("webhook_url", "")))
        self.sw_disc_start_stop.setChecked(bool(disc.get("notify_start_stop", True)))
        self.sw_disc_battles.setChecked(bool(disc.get("notify_battles", True)))
        self.sw_disc_errors.setChecked(bool(disc.get("notify_errors", True)))
        self.sw_disc_breaks.setChecked(bool(disc.get("notify_breaks", True)))
        self.sw_disc_shots.setChecked(bool(disc.get("attach_screenshots", True)))
        self.spn_disc_summary.setValue(int(disc.get("summary_interval_min", 30)))
        self.sw_disc_remote.setChecked(bool(disc.get("remote_control_enabled", False)))
        self.inp_disc_token.setText(str(disc.get("bot_token", "")))
        self.inp_disc_channel.setText(str(disc.get("channel_id", "")))
        self.inp_disc_users.setText(str(disc.get("allowed_user_ids", "")))
        self.inp_disc_prefix.setText(str(disc.get("command_prefix", "!")))
        self.spn_disc_poll.setValue(float(disc.get("poll_interval_sec", 4.0)))

        # Memory settings
        self.sw_mem_enabled.setChecked(bool(mem.get("enabled", True)))
        self.sw_mem_reflect.setChecked(bool(mem.get("ai_reflection_enabled", True)))
        self.sw_mem_skip_th.setChecked(bool(mem.get("skip_weak_th", True)))
        self.spn_mem_min_samples.setValue(int(mem.get("skip_min_samples", 3)))
        self.spn_mem_min_stars.setValue(float(mem.get("skip_min_avg_stars", 1.0)))
        self.spn_mem_max_lessons.setValue(int(mem.get("max_lessons_in_prompt", 10)))
        self._refresh_memory_view()

        self.inp_window_title.setText(self.cfg.get("window_title", "Clash of Clans"))
        self.inp_village_name.setText(self.cfg.get("village_name", "-DEAN-"))
        self.spn_action_delay.setValue(float(auto.get("action_delay_sec", 0.35)))
        self.spn_max_actions.setValue(int(auto.get("max_actions_per_session", 0)))
        self.spn_jitter_px.setValue(int(auto.get("click_jitter_px", 4)))
        self.spn_user_idle.setValue(int(auto.get("user_idle_resume_sec", 8)))

        for key, switches in self._switch_pairs.items():
            val = bool(auto.get(key, False))
            for sw in switches:
                sw.blockSignals(True)
                sw.setChecked(val)
                sw.blockSignals(False)

        self.sidebar_target.setText(f"Google Play Games · {self.cfg.get('window_title', 'Clash of Clans')}")

    def _collect_cfg_from_ui(self) -> Dict[str, Any]:
        self.cfg["window_title"] = self.inp_window_title.text().strip() or "Clash of Clans"
        self.cfg["village_name"] = self.inp_village_name.text().strip()
        self.cfg["theme"] = self.theme_key

        ai = self.cfg.setdefault("ai", {})
        ai["provider"] = self.cmb_provider.currentText()
        ai["base_url"] = self.inp_base_url.text().strip() or "https://api.openai.com/v1"
        ai["api_key"] = self.inp_api_key.text().strip()
        ai["model"] = self.inp_model.text().strip() or "gpt-4o-mini"
        ai["cycle_interval_sec"] = float(self.spn_interval.value())
        ai["image_max_width"] = int(self.spn_img_width.value())
        ai["temperature"] = float(self.spn_temp.value())
        ai["timeout_sec"] = float(self.spn_timeout.value())
        ai["max_batch_actions"] = int(self.spn_max_batch.value())
        ai["coordinate_grid"] = bool(self.sw_coord_grid.isChecked())
        ai["skip_unchanged_frames"] = bool(self.sw_frame_diff.isChecked())
        ai["frame_diff_threshold"] = float(self.spn_diff_thresh.value())
        ai["max_skipped_cycles"] = int(self.spn_max_skips.value())
        ai["input_cost_per_1m"] = float(self.spn_in_cost.value())
        ai["output_cost_per_1m"] = float(self.spn_out_cost.value())
        ai["custom_instructions"] = self.txt_prompt.toPlainText().strip()

        atk = self.cfg.setdefault("attack", {})
        atk["strategy"] = self.cmb_strategy.currentText()
        atk["loot_match_mode"] = self.cmb_loot_mode.currentData() or "either"
        atk["min_gold"] = int(self.spn_min_gold.value())
        atk["min_elixir"] = int(self.spn_min_elixir.value())
        atk["min_dark_elixir"] = int(self.spn_min_de.value())
        atk["max_next_skips"] = int(self.spn_max_next.value())
        atk["end_battle_min_percent"] = int(self.spn_end_pct.value())
        atk["prefer_dead_bases"] = bool(self.sw_prefer_dead.isChecked())
        atk["end_battle_early"] = bool(self.sw_end_early.isChecked())
        atk["use_hero_abilities"] = bool(self.sw_hero_abilities.isChecked())

        rec = self.cfg.setdefault("recovery", {})
        rec["stuck_detection"] = bool(self.sw_stuck_recovery.isChecked())
        rec["stuck_max_repeats"] = int(self.spn_stuck_repeats.value())

        sched = self.cfg.setdefault("schedule", {})
        sched["breaks_enabled"] = bool(self.sw_breaks_enabled.isChecked())
        sched["work_minutes"] = int(self.spn_work_min.value())
        sched["break_minutes"] = int(self.spn_break_min.value())
        sched["break_jitter_pct"] = int(self.spn_break_jitter.value())
        sched["active_hours_enabled"] = bool(self.sw_active_hours.isChecked())
        sched["active_start_hour"] = int(self.spn_start_hour.value())
        sched["active_end_hour"] = int(self.spn_end_hour.value())
        sched["stop_after_minutes"] = int(self.spn_stop_after.value())

        disc = self.cfg.setdefault("discord", {})
        disc["enabled"] = bool(self.sw_discord_enabled.isChecked())
        disc["webhook_url"] = self.inp_discord_webhook.text().strip()
        disc["notify_start_stop"] = bool(self.sw_disc_start_stop.isChecked())
        disc["notify_battles"] = bool(self.sw_disc_battles.isChecked())
        disc["notify_errors"] = bool(self.sw_disc_errors.isChecked())
        disc["notify_breaks"] = bool(self.sw_disc_breaks.isChecked())
        disc["attach_screenshots"] = bool(self.sw_disc_shots.isChecked())
        disc["summary_interval_min"] = int(self.spn_disc_summary.value())
        disc["remote_control_enabled"] = bool(self.sw_disc_remote.isChecked())
        disc["bot_token"] = self.inp_disc_token.text().strip()
        disc["channel_id"] = self.inp_disc_channel.text().strip()
        disc["allowed_user_ids"] = self.inp_disc_users.text().strip()
        disc["command_prefix"] = self.inp_disc_prefix.text().strip() or "!"
        disc["poll_interval_sec"] = float(self.spn_disc_poll.value())

        mem = self.cfg.setdefault("memory", {})
        mem["enabled"] = bool(self.sw_mem_enabled.isChecked())
        mem["ai_reflection_enabled"] = bool(self.sw_mem_reflect.isChecked())
        mem["skip_weak_th"] = bool(self.sw_mem_skip_th.isChecked())
        mem["skip_min_samples"] = int(self.spn_mem_min_samples.value())
        mem["skip_min_avg_stars"] = float(self.spn_mem_min_stars.value())
        mem["max_lessons_in_prompt"] = int(self.spn_mem_max_lessons.value())

        auto = self.cfg.setdefault("automation", {})
        for key, switches in self._switch_pairs.items():
            if switches:
                auto[key] = bool(switches[0].isChecked())
        auto["action_delay_sec"] = float(self.spn_action_delay.value())
        auto["max_actions_per_session"] = int(self.spn_max_actions.value())
        auto["click_jitter_px"] = int(self.spn_jitter_px.value())
        auto["user_idle_resume_sec"] = int(self.spn_user_idle.value())

        self.sidebar_target.setText(f"Google Play Games · {self.cfg['window_title']}")
        return self.cfg

    def _save_from_ui(self) -> None:
        cfg = self._collect_cfg_from_ui()
        save_config(cfg)
        self.engine.update_config(cfg)
        self._sync_discord_remote()
        self.lbl_api_status.setText("Saved settings to config.local.json.")
        self._on_log("INFO", f"{time.strftime('%H:%M:%S')} [INFO] Settings saved.")

    def _save_discord_settings(self) -> None:
        cfg = self._collect_cfg_from_ui()
        save_config(cfg)
        self.engine.update_config(cfg)
        self._sync_discord_remote()
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        self.lbl_discord_status.setStyleSheet(f"color: {c['success']}; font-weight: 600;")
        remote_msg = " Remote listener active." if self.discord_remote.is_running else ""
        self.lbl_discord_status.setText(f"Saved Discord settings to config.local.json.{remote_msg}")
        self._on_log("INFO", f"{time.strftime('%H:%M:%S')} [INFO] Discord settings saved.{remote_msg}")

    def _toggle_secret_field(self, field: QLineEdit, btn: QPushButton) -> None:
        if field.echoMode() == QLineEdit.EchoMode.Password:
            field.setEchoMode(QLineEdit.EchoMode.Normal)
            btn.setText("Hide")
        else:
            field.setEchoMode(QLineEdit.EchoMode.Password)
            btn.setText("Show")

    def _sync_discord_remote(self) -> None:
        disc_cfg = self.cfg.get("discord", {})
        if disc_cfg.get("remote_control_enabled", False):
            self.discord_remote.start(disc_cfg)
        else:
            self.discord_remote.stop()

    def _test_discord_webhook(self) -> None:
        cfg = self._collect_cfg_from_ui()
        save_config(cfg)
        self.btn_test_webhook.setEnabled(False)
        self.lbl_discord_status.setText("Sending test notification to Discord...")

        def worker():
            notifier = DiscordNotifier(cfg.get("discord", {}))
            ok, msg = notifier.test_webhook()
            self.signals.discord_test_finished.emit(ok, msg)

        threading.Thread(target=worker, daemon=True).start()

    def _test_discord_bot(self) -> None:
        cfg = self._collect_cfg_from_ui()
        save_config(cfg)
        self.btn_test_bot.setEnabled(False)
        self.lbl_discord_status.setText("Testing Discord Bot Token & Channel ID...")

        def worker():
            notifier = DiscordNotifier(cfg.get("discord", {}))
            ok, msg = notifier.test_bot_connection()
            self.signals.discord_test_finished.emit(ok, msg)

        threading.Thread(target=worker, daemon=True).start()

    def _on_discord_test_result(self, ok: bool, msg: str) -> None:
        self.btn_test_webhook.setEnabled(True)
        self.btn_test_bot.setEnabled(True)
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        color = c["success"] if ok else c["danger"]
        self.lbl_discord_status.setStyleSheet(f"color: {color}; font-weight: 600;")
        self.lbl_discord_status.setText(msg)
        self._on_log("INFO" if ok else "ERROR", f"{time.strftime('%H:%M:%S')} [{'OK' if ok else 'ERROR'}] {msg}")

    def _refresh_memory_view(self) -> None:
        mem = self.engine.memory
        lines = [mem.summary_text()]
        vmap = mem.get_village_map()
        landmarks = sorted(
            vmap.get("landmarks", {}).values(),
            key=lambda x: int(x.get("count", 0)),
            reverse=True,
        )[:10]
        if landmarks:
            lines.append("\nVerified UI / Village Landmarks:")
            for lm in landmarks:
                lines.append(
                    f"• [{lm['screen']}] '{lm['label']}' -> ({lm['x']:.3f}, {lm['y']:.3f}) [{lm['count']}x]"
                )
        avoid = vmap.get("avoid", [])[-8:]
        if avoid:
            lines.append("\nAvoid Spots (previously stuck):")
            for a in avoid:
                lines.append(f"• [{a['screen']}] ({a['x']:.3f}, {a['y']:.3f}) — {a['reason']}")
        events = mem.get_village_events(limit=8)
        if events:
            lines.append("\nRecent Village Actions:")
            for ev in reversed(events):
                lines.append(f"• {ev.get('at', '')} [{ev.get('category', '')}] {ev.get('summary', '')}")
        self.txt_memory_view.setPlainText("\n".join(lines))

    def _add_manual_lesson(self) -> None:
        text = self.inp_manual_lesson.text().strip()
        if not text:
            return
        cat = self.cmb_lesson_cat.currentText()
        self.engine.memory.add_lesson(cat, text, source="user")
        self.inp_manual_lesson.clear()
        self._refresh_memory_view()
        self._on_log("INFO", f"{time.strftime('%H:%M:%S')} [LEARN] Added manual {cat} lesson: {text}")

    def _clear_memory_confirmed(self) -> None:
        ans = QMessageBox.question(
            self,
            "Clear All Memory",
            "Reset all learned attack stats, UI landmarks, avoid spots, and lessons?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.engine.memory.clear_all()
            self._refresh_memory_view()
            self._on_log("INFO", f"{time.strftime('%H:%M:%S')} [MEMORY] Cleared all learned memory.")

    def _on_discord_command(self, cmd: str, arg: str, author: str) -> None:
        """Handle two-way Discord remote-control commands safely on the Qt main thread."""
        prefix = self.cfg.get("discord", {}).get("command_prefix", "!") or "!"

        def send_reply(title: str, desc: str = "", color: int = COLOR_INFO, fields=None, frame=None) -> None:
            threading.Thread(
                target=self.discord_remote.reply_embed,
                kwargs={"title": title, "description": desc, "color": color, "fields": fields, "frame_bgr": frame},
                daemon=True,
            ).start()

        if cmd in ("help", "commands"):
            send_reply(
                "COC AI Bot — Discord Commands",
                f"Control your PC bot remotely (requested by **@{author}**):",
                color=COLOR_INFO,
                fields=[
                    (f"{prefix}status", "Live status, loot/hr, stars & API cost", False),
                    (f"{prefix}screen", "Capture & upload live Clash of Clans screenshot", False),
                    (f"{prefix}memory", "View learned attack stats & AI self-reflection lessons", False),
                    (f"{prefix}start / {prefix}pause / {prefix}stop", "Start, pause/resume, or stop the bot", False),
                    (f"{prefix}dryrun on|off", "Toggle Observe-Only Dry-Run mode", False),
                    (f"{prefix}zoom", "Send zoom-out mouse wheel notches", False),
                    (f"{prefix}logs [n]", "Show the last N log lines (default 15)", False),
                ],
            )
        elif cmd == "status":
            state = "Paused" if self.engine.is_paused else ("Running" if self.engine.is_running else "Idle")
            send_reply(
                f"Bot Status: {state}",
                f"Last observation: {self._last_stats.last_observation}",
                color=COLOR_SUCCESS if self.engine.is_running else COLOR_INFO,
                fields=self.engine._summary_fields(),
            )
        elif cmd in ("screen", "screenshot", "ss"):
            title = self.cfg.get("window_title", "Clash of Clans")
            frame, info, status = capture_window(title)
            if frame is not None and info is not None:
                send_reply(
                    f"Live Screenshot — {info.title}",
                    f"Captured `{frame.shape[1]}x{frame.shape[0]}` via `{status}`.",
                    color=COLOR_INFO,
                    frame=frame,
                )
            else:
                send_reply("Screenshot Failed", f"`{status}`", color=COLOR_DANGER)
        elif cmd == "start":
            if self.engine.is_running:
                send_reply("Already Running", "The bot is already running.", color=COLOR_WARNING)
            else:
                cfg = self._collect_cfg_from_ui()
                save_config(cfg)
                self.engine.start(cfg)
                send_reply("Start Command Accepted", f"Starting bot (triggered by **@{author}**).", color=COLOR_SUCCESS)
        elif cmd in ("pause", "resume"):
            if not self.engine.is_running:
                send_reply("Not Running", "Start the bot first before pausing.", color=COLOR_WARNING)
            else:
                paused = self.engine.pause_toggle()
                send_reply(
                    "Bot Paused" if paused else "Bot Resumed",
                    f"Triggered by **@{author}**.",
                    color=COLOR_WARNING if paused else COLOR_SUCCESS,
                )
        elif cmd == "stop":
            if not self.engine.is_running:
                send_reply("Already Idle", "The bot is not running.", color=COLOR_INFO)
            else:
                self.engine.stop()
                send_reply("Stop Command Accepted", f"Stopping bot (triggered by **@{author}**).", color=COLOR_DANGER)
        elif cmd == "dryrun":
            val = arg.strip().lower()
            if val in ("on", "true", "1", "yes"):
                new_val = True
            elif val in ("off", "false", "0", "no"):
                new_val = False
            else:
                cur = bool(self.cfg.get("automation", {}).get("dry_run", True))
                send_reply(
                    "Dry-Run Mode",
                    f"Currently **{'ON' if cur else 'OFF'}**. Use `{prefix}dryrun on` or `{prefix}dryrun off`.",
                )
                return
            for sw in self._switch_pairs.get("dry_run", []):
                sw.blockSignals(True)
                sw.setChecked(new_val)
                sw.blockSignals(False)
            self.cfg.setdefault("automation", {})["dry_run"] = new_val
            save_config(self.cfg)
            self.engine.update_config(self.cfg)
            send_reply(
                f"Dry-Run Turned {'ON' if new_val else 'OFF'}",
                f"Updated remotely by **@{author}**.",
                color=COLOR_WARNING if not new_val else COLOR_SUCCESS,
            )
        elif cmd == "zoom":
            title = self.cfg.get("window_title", "Clash of Clans")
            info = find_game_window(title)
            if info:
                notches = int(self.cfg.get("automation", {}).get("zoom_notches", 12))
                zoom_out_village(info, notches=notches, focus=True)
                send_reply("Zoomed Out", f"Sent {notches} zoom-out notches to `{info.title}`.", color=COLOR_SUCCESS)
            else:
                send_reply("Zoom Failed", f"Window `{title}` not found.", color=COLOR_DANGER)
        elif cmd in ("memory", "learn", "lessons"):
            send_reply(
                "Self-Learning Memory Summary",
                f"```\n{self.engine.memory.summary_text()[:3800]}\n```",
                color=COLOR_INFO,
            )
        elif cmd == "logs":
            try:
                count = max(1, min(30, int(arg))) if arg else 15
            except Exception:
                count = 15
            tail = "\n".join(line for _lvl, line in self._logs[-count:]) or "(no logs yet)"
            send_reply(f"Last {count} Log Lines", f"```\n{tail[-3800:]}\n```", color=COLOR_INFO)
        else:
            send_reply("Unknown Command", f"Unknown `{prefix}{cmd}`. Send `{prefix}help` for valid commands.", color=COLOR_WARNING)

    def _on_grid_toggled(self, checked: bool) -> None:
        self.cfg.setdefault("ai", {})["coordinate_grid"] = checked
        save_config(self.cfg)

    def _on_switch_toggled(self, key: str, checked: bool, source: ToggleSwitch) -> None:
        for sw in self._switch_pairs.get(key, []):
            if sw is not source:
                sw.blockSignals(True)
                sw.setChecked(checked)
                sw.blockSignals(False)
        self.cfg.setdefault("automation", {})[key] = checked
        save_config(self.cfg)

    def _on_provider_changed(self, name: str) -> None:
        preset = PROVIDER_PRESETS.get(name)
        if preset and name != "Custom":
            self.inp_base_url.setText(str(preset["base_url"]))
            self.inp_model.setText(str(preset["model"]))
            self.spn_in_cost.setValue(float(preset.get("input_cost_per_1m", 0.0)))
            self.spn_out_cost.setValue(float(preset.get("output_cost_per_1m", 0.0)))

    def _toggle_key_visibility(self) -> None:
        if self.inp_api_key.echoMode() == QLineEdit.EchoMode.Password:
            self.inp_api_key.setEchoMode(QLineEdit.EchoMode.Normal)
            self.btn_toggle_key.setText("Hide")
        else:
            self.inp_api_key.setEchoMode(QLineEdit.EchoMode.Password)
            self.btn_toggle_key.setText("Show")

    # ------------------------------------------------------------------
    # Actions: Start / Pause / Stop / Test
    # ------------------------------------------------------------------
    def _hero_start_or_stop(self) -> None:
        if self.engine.is_running:
            self._stop_bot()
        else:
            self._start_bot()

    def _start_bot(self) -> None:
        cfg = self._collect_cfg_from_ui()
        save_config(cfg)

        base_url = cfg["ai"]["base_url"]
        api_key = cfg["ai"]["api_key"]
        if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
            QMessageBox.warning(
                self,
                "API Key Required",
                "Enter your OpenAI-compatible API key in the 'AI & API' tab first\n"
                "(or choose Ollama / LM Studio for a local model).",
            )
            self._switch_page(2)
            return

        self.engine.start(cfg)

    def _toggle_pause(self) -> None:
        self.engine.pause_toggle()

    def _stop_bot(self) -> None:
        self.engine.stop()

    def _test_api_connection(self) -> None:
        cfg = self._collect_cfg_from_ui()
        save_config(cfg)
        self.btn_test_api.setEnabled(False)
        self.lbl_api_status.setText("Testing OpenAI-compatible API connection...")

        def worker():
            client = OpenAIVisionClient(
                base_url=cfg["ai"]["base_url"],
                api_key=cfg["ai"]["api_key"],
                model=cfg["ai"]["model"],
                timeout=cfg["ai"]["timeout_sec"],
            )
            ok, msg = client.test_connection()
            self.signals.api_test_finished.emit(ok, msg)

        threading.Thread(target=worker, daemon=True).start()

    def _on_api_test_result(self, ok: bool, msg: str) -> None:
        self.btn_test_api.setEnabled(True)
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        color = c["success"] if ok else c["danger"]
        self.lbl_api_status.setStyleSheet(f"color: {color}; font-weight: 600;")
        self.lbl_api_status.setText(msg)
        self._on_log("INFO" if ok else "ERROR", f"{time.strftime('%H:%M:%S')} [{'OK' if ok else 'ERROR'}] {msg}")

    def _detect_gpg_window(self) -> None:
        title = self.inp_window_title.text().strip() or "Clash of Clans"
        info = find_game_window(title)
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        if info:
            self.lbl_gpg_status.setStyleSheet(f"color: {c['success']}; font-weight: 600;")
            self.lbl_gpg_status.setText(
                f"Detected '{info.title}' ({info.process_name}) — client area {info.width}x{info.height} "
                f"at ({info.client_x}, {info.client_y})."
            )
        else:
            self.lbl_gpg_status.setStyleSheet(f"color: {c['danger']}; font-weight: 600;")
            self.lbl_gpg_status.setText(
                f"Window '{title}' not found. Open Clash of Clans in Google Play Games on PC and try again."
            )

    def _test_gpg_capture(self) -> None:
        title = self.inp_window_title.text().strip() or "Clash of Clans"
        frame, info, status = capture_window(title)
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        if frame is not None and info is not None:
            show_grid = bool(self.sw_coord_grid.isChecked())
            preview_img = (
                draw_coordinate_grid(frame, divisions=int(self.cfg.get("ai", {}).get("grid_divisions", 10)))
                if show_grid
                else frame
            )
            pix = _bgr_to_qpixmap(preview_img, 680, 360)
            self.gpg_preview.setPixmap(pix)
            self.dash_preview.setPixmap(_bgr_to_qpixmap(preview_img, 480, 260))
            self.lbl_gpg_status.setStyleSheet(f"color: {c['success']}; font-weight: 600;")
            grid_txt = " + 0.0-1.0 AI grid" if show_grid else ""
            self.lbl_gpg_status.setText(
                f"Captured '{info.title}' via {status} ({frame.shape[1]}x{frame.shape[0]}){grid_txt}."
            )
        else:
            self.lbl_gpg_status.setStyleSheet(f"color: {c['danger']}; font-weight: 600;")
            self.lbl_gpg_status.setText(f"Capture failed: {status}")

    def _zoom_out_gpg(self) -> None:
        title = self.inp_window_title.text().strip() or "Clash of Clans"
        info = find_game_window(title)
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        if not info:
            self.lbl_gpg_status.setStyleSheet(f"color: {c['danger']}; font-weight: 600;")
            self.lbl_gpg_status.setText(f"Window '{title}' not found. Launch Clash of Clans first.")
            return
        notches = int(self.cfg.get("automation", {}).get("zoom_notches", 12))
        zoom_out_village(info, notches=notches, focus=True)
        self.lbl_gpg_status.setStyleSheet(f"color: {c['success']}; font-weight: 600;")
        self.lbl_gpg_status.setText(f"Sent {notches} zoom-out wheel notches to '{info.title}'.")
        self._on_log("ACTION", f"{time.strftime('%H:%M:%S')} [ACTION] Manual zoom-out ({notches} wheel notches).")

    # ------------------------------------------------------------------
    # Engine Signal Handlers
    # ------------------------------------------------------------------
    def _update_status_pill(self, running: bool, paused: bool) -> None:
        c = SCHEMES.get(self.theme_key, SCHEMES["night"])
        if running and paused:
            self.sidebar_pill.setText("● Paused")
            self.sidebar_pill.setStyleSheet(
                f"border-radius:11px; padding:4px 10px; font-weight:700; "
                f"border:1px solid {c['warning']}; color:{c['warning']}; background:{c['surface2']};"
            )
        elif running:
            self.sidebar_pill.setText("● Running")
            self.sidebar_pill.setStyleSheet(
                f"border-radius:11px; padding:4px 10px; font-weight:700; "
                f"border:1px solid {c['success']}; color:{c['success']}; background:{c['surface2']};"
            )
        else:
            self.sidebar_pill.setText("● Idle")
            self.sidebar_pill.setStyleSheet(
                f"border-radius:11px; padding:4px 10px; font-weight:700; "
                f"border:1px solid {c['border']}; color:{c['muted']}; background:{c['surface2']};"
            )

    def _on_state_change(self, running: bool, paused: bool) -> None:
        self._update_status_pill(running, paused)
        self.sidebar_start_btn.setEnabled(not running)
        self.sidebar_pause_btn.setEnabled(running)
        self.sidebar_stop_btn.setEnabled(running)
        self.sidebar_pause_btn.setText("▶ Resume" if paused else "⏸ Pause")

        for w in self._lockable_widgets:
            w.setEnabled(not running)

        if running and paused:
            self.hero_title.setText("The bot is paused.")
            self.hero_sub.setText("Click Resume in the sidebar to continue AI vision cycles, or Stop to unlock settings.")
            self.hero_action_btn.setText("■  STOP")
        elif running:
            mode = "Dry-Run (Observe-Only)" if self.cfg.get("automation", {}).get("dry_run", True) else "Live Control"
            self.hero_title.setText("The bot is playing.")
            self.hero_sub.setText(f"Mode: {mode} · Settings are locked while running. Stop the bot to change them.")
            self.hero_action_btn.setText("■  STOP")
        else:
            self.hero_title.setText("The bot is ready.")
            self.hero_sub.setText("Press Start to run AI vision on Google Play Games for PC.")
            self.hero_action_btn.setText("▶  START")

    def _on_stats(self, st: SessionStats) -> None:
        self._last_stats = st
        elapsed_hr = max(1.0 / 3600.0, (time.time() - st.started_at) / 3600.0) if st.started_at > 0 else 1.0

        self.val_cycles.setText(f"{st.cycles:,}")
        cost_txt = f"${st.estimated_cost_usd:.4f}" if st.estimated_cost_usd > 0 else "$0.00"
        self.sub_cycles.setText(f"{cost_txt} · {st.last_latency_ms}ms · {st.calls_saved} saved")

        self.val_actions.setText(f"{st.actions_executed:,}")
        self.sub_actions.setText(
            f"{st.actions_simulated} dry-run · {st.recoveries} recov · {st.errors} err"
        )

        self.val_gold.setText(_fmt_int(st.gold))
        if st.gold_gained > 0:
            self.sub_gold.setText(f"+{st.gold_gained:,} ({int(st.gold_gained / elapsed_hr):,} / hour)")
        else:
            self.sub_gold.setText("AI vision read")

        self.val_elixir.setText(_fmt_int(st.elixir))
        if st.elixir_gained > 0:
            self.sub_elixir.setText(f"+{st.elixir_gained:,} ({int(st.elixir_gained / elapsed_hr):,} / hour)")
        else:
            self.sub_elixir.setText("AI vision read")

        self.val_dark.setText(_fmt_int(st.dark_elixir))
        if st.dark_elixir_gained > 0:
            de_part = f"+{st.dark_elixir_gained:,} ({int(st.dark_elixir_gained / elapsed_hr):,}/hr)"
        else:
            de_part = f"Builders: {st.builders_free if st.builders_free is not None else '—'}"
        atk_txt = f" · Atk:{st.attacks_started} Skip:{st.bases_skipped}" if (st.attacks_started or st.bases_skipped) else ""
        self.sub_dark.setText(f"{de_part}{atk_txt}")

        # Stars per attack strip
        star_vals = (st.stars_0, st.stars_1, st.stars_2, st.stars_3)
        for lbl, val in zip(self.star_labels, star_vals):
            lbl.setText(f"{val:,}")

        # Runtime subtext (break timer)
        if st.on_break and st.break_remaining_sec > 0:
            bm, bs = divmod(st.break_remaining_sec, 60)
            self.sub_runtime.setText(f"Break: {bm:02d}:{bs:02d} left")
        elif st.next_break_in_sec > 0:
            nm, ns = divmod(st.next_break_in_sec, 60)
            self.sub_runtime.setText(f"Next break in {nm:02d}:{ns:02d}")
        elif st.user_mouse_paused:
            self.sub_runtime.setText("Yielding to user mouse")
        else:
            self.sub_runtime.setText("Session uptime")

        self.lbl_screen_state.setText(f"Screen: {st.screen_state}")
        enemy_part = f" · Enemy: {st.last_enemy_loot}" if st.last_enemy_loot else ""
        self.lbl_village_state.setText(
            f"Village: {st.village_name or self.cfg.get('village_name', '—')} · Capture: {st.capture_method}{enemy_part}"
        )
        self.lbl_observation.setText(st.last_observation)
        self.lbl_last_action.setText(st.last_action_text)

    def _on_frame(self, frame_bgr: np.ndarray, _decision) -> None:
        self.dash_preview.setPixmap(_bgr_to_qpixmap(frame_bgr, 480, 260))

    def _tick_runtime(self) -> None:
        if self.engine.is_running and self._last_stats.started_at > 0:
            elapsed = max(0, int(time.time() - self._last_stats.started_at))
            hrs, rem = divmod(elapsed, 3600)
            mins, secs = divmod(rem, 60)
            self.val_runtime.setText(f"{hrs:02d}:{mins:02d}:{secs:02d}")

    # ------------------------------------------------------------------
    # Logs
    # ------------------------------------------------------------------
    def _on_log(self, level: str, line: str) -> None:
        self._logs.append((level.upper(), line))
        if len(self._logs) > 2000:
            self._logs = self._logs[-2000:]
        if self._passes_log_filter(level.upper(), line):
            self.log_view.appendPlainText(line)

    def _passes_log_filter(self, level: str, line: str) -> bool:
        mode = self.cmb_log_filter.currentText()
        if mode == "Important only" and level not in ("WARN", "ERROR", "ACTION", "INFO"):
            return False
        if mode == "AI decisions" and level != "AI":
            return False
        if mode == "Actions only" and level != "ACTION":
            return False
        query = self.inp_log_search.text().strip().lower()
        if query and query not in line.lower():
            return False
        return True

    def _refresh_log_view(self) -> None:
        lines = [line for lvl, line in self._logs if self._passes_log_filter(lvl, line)]
        self.log_view.setPlainText("\n".join(lines))

    def _copy_logs(self) -> None:
        QApplication.clipboard().setText(self.log_view.toPlainText())

    def _clear_logs(self) -> None:
        self._logs.clear()
        self.log_view.clear()

    def _open_log_folder(self) -> None:
        os.makedirs(LOGS_DIR, exist_ok=True)
        subprocess.Popen(["explorer", LOGS_DIR])

    def closeEvent(self, event) -> None:
        self.discord_remote.stop()
        self.engine.stop()
        super().closeEvent(event)


def launch_dashboard() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    win = COCDashboardWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(launch_dashboard())
