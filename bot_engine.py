"""Background AI Vision Bot engine for Google Play Games on PC."""

from __future__ import annotations

import copy
import datetime
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from ai_client import AIDecision, OpenAIVisionClient
from capture import (
    capture_window,
    check_corner_failsafe,
    click_norm,
    drag_norm,
    press_key,
)

LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")


@dataclass
class SessionStats:
    running: bool = False
    paused: bool = False
    started_at: float = 0.0
    cycles: int = 0
    actions_executed: int = 0
    actions_simulated: int = 0
    errors: int = 0
    total_tokens: int = 0
    last_latency_ms: int = 0
    screen_state: str = "Idle"
    village_name: str = ""
    gold: Optional[int] = None
    elixir: Optional[int] = None
    dark_elixir: Optional[int] = None
    builders_free: Optional[int] = None
    last_observation: str = "Waiting to start..."
    last_action_text: str = "-"
    capture_method: str = "-"
    window_status: str = "Not checked"
    recent_history: List[str] = field(default_factory=list)


def annotate_preview(frame_bgr: np.ndarray, decision: Optional[AIDecision]) -> np.ndarray:
    """Draw AI click/drag target overlay on a copy of the screenshot for the dashboard."""
    vis = frame_bgr.copy()
    if not decision:
        return vis
    h, w = vis.shape[:2]
    act = decision.action
    if act.type == "click" and act.x_norm is not None and act.y_norm is not None:
        px = int(round(act.x_norm * (w - 1)))
        py = int(round(act.y_norm * (h - 1)))
        cv2.circle(vis, (px, py), 24, (92, 59, 255), 4)  # #FF3B5C in BGR
        cv2.circle(vis, (px, py), 6, (56, 185, 255), -1)  # gold center
        cv2.line(vis, (px - 34, py), (px + 34, py), (92, 59, 255), 2)
        cv2.line(vis, (px, py - 34), (px, py + 34), (92, 59, 255), 2)
    elif (
        act.type == "drag"
        and act.x_norm is not None
        and act.y_norm is not None
        and act.x2_norm is not None
        and act.y2_norm is not None
    ):
        p1 = (int(round(act.x_norm * (w - 1))), int(round(act.y_norm * (h - 1))))
        p2 = (int(round(act.x2_norm * (w - 1))), int(round(act.y2_norm * (h - 1))))
        cv2.arrowedLine(vis, p1, p2, (92, 59, 255), 4, tipLength=0.18)
    return vis


class BotEngine:
    """Runs the capture -> AI vision -> Win32 action loop in a worker thread."""

    def __init__(
        self,
        on_log: Optional[Callable[[str, str], None]] = None,
        on_stats: Optional[Callable[[SessionStats], None]] = None,
        on_frame: Optional[Callable[[np.ndarray, Optional[AIDecision]], None]] = None,
        on_state_change: Optional[Callable[[bool, bool], None]] = None,
    ):
        self.on_log = on_log
        self.on_stats = on_stats
        self.on_frame = on_frame
        self.on_state_change = on_state_change

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._cfg_lock = threading.Lock()
        self._cfg: Dict[str, Any] = {}
        self.stats = SessionStats()
        self._log_file_path: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def update_config(self, cfg: Dict[str, Any]) -> None:
        with self._cfg_lock:
            self._cfg = copy.deepcopy(cfg)

    def _get_config(self) -> Dict[str, Any]:
        with self._cfg_lock:
            return copy.deepcopy(self._cfg)

    def _emit_log(self, level: str, message: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"{ts} [{level}] {message}"
        if self._log_file_path:
            try:
                with open(self._log_file_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass
        if self.on_log:
            self.on_log(level, line)

    def _emit_stats(self) -> None:
        if self.on_stats:
            self.on_stats(copy.deepcopy(self.stats))

    def _emit_state(self) -> None:
        if self.on_state_change:
            self.on_state_change(self.stats.running, self.stats.paused)

    def start(self, cfg: Dict[str, Any]) -> bool:
        if self.is_running:
            return False

        self.update_config(cfg)
        os.makedirs(LOGS_DIR, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_file_path = os.path.join(LOGS_DIR, f"session_{stamp}.log")

        self._stop_event.clear()
        self._pause_event.clear()
        self.stats = SessionStats(
            running=True,
            paused=False,
            started_at=time.time(),
            screen_state="Starting...",
            last_observation="Starting AI Vision loop...",
        )
        self._emit_state()
        self._emit_stats()

        self._thread = threading.Thread(target=self._run_loop, name="COC-AI-Bot", daemon=True)
        self._thread.start()
        return True

    def pause_toggle(self) -> bool:
        if not self.is_running:
            return False
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.stats.paused = False
            self._emit_log("INFO", "Bot resumed.")
        else:
            self._pause_event.set()
            self.stats.paused = True
            self._emit_log("INFO", "Bot paused.")
        self._emit_state()
        self._emit_stats()
        return self.stats.paused

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        if self._thread and self._thread.is_alive():
            self._emit_log("INFO", "Stopping bot...")

    def _is_category_allowed(self, category: str, auto_cfg: Dict[str, Any]) -> bool:
        known_switches = {
            "collect_resources",
            "dismiss_popups",
            "claim_rewards",
            "auto_attack",
            "auto_upgrade",
            "builder_base",
            "clan_donations",
        }
        if category in known_switches:
            return bool(auto_cfg.get(category, False))
        return True

    def _run_loop(self) -> None:
        cfg = self._get_config()
        ai_cfg = cfg.get("ai", {})
        base_url = ai_cfg.get("base_url", "https://api.openai.com/v1")
        model = ai_cfg.get("model", "gpt-4o-mini")
        api_key = ai_cfg.get("api_key", "")
        timeout = float(ai_cfg.get("timeout_sec", 30.0))

        self._emit_log("INFO", f"Starting COC AI Bot | Model: {model} | Endpoint: {base_url}")
        if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
            self._emit_log("WARN", "API key is empty — remote endpoints will reject requests unless configured.")

        client = OpenAIVisionClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout,
        )

        try:
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.25)
                    continue

                cfg = self._get_config()
                auto_cfg = cfg.get("automation", {})
                ai_cfg = cfg.get("ai", {})
                window_title = cfg.get("window_title", "Clash of Clans")
                interval = max(1.0, float(ai_cfg.get("cycle_interval_sec", 4.0)))
                max_actions = int(auto_cfg.get("max_actions_per_session", 0))

                if auto_cfg.get("corner_failsafe", True) and check_corner_failsafe():
                    self._emit_log("WARN", "Failsafe triggered (mouse in top-left corner). Stopping bot.")
                    break

                if max_actions > 0 and self.stats.actions_executed >= max_actions:
                    self._emit_log("INFO", f"Reached max actions per session ({max_actions}). Stopping bot.")
                    break

                frame, win_info, status_msg = capture_window(window_title)
                if frame is None or win_info is None:
                    self.stats.window_status = status_msg
                    self.stats.screen_state = "Waiting for game"
                    self.stats.last_observation = status_msg
                    self._emit_log("WARN", f"Capture skipped: {status_msg}")
                    self._emit_stats()
                    self._sleep_interruptible(interval)
                    continue

                self.stats.capture_method = status_msg
                self.stats.window_status = f"{win_info.title} ({win_info.width}x{win_info.height})"

                try:
                    decision = client.analyze_screen(frame, cfg, self.stats.recent_history)
                except Exception as exc:
                    self.stats.errors += 1
                    self.stats.last_observation = f"AI error: {exc}"
                    self._emit_log("ERROR", f"AI request failed: {exc}")
                    self._emit_stats()
                    self._sleep_interruptible(interval)
                    continue

                self.stats.cycles += 1
                self.stats.last_latency_ms = decision.latency_ms
                self.stats.total_tokens += decision.tokens_used
                self.stats.screen_state = decision.screen
                if decision.village_name:
                    self.stats.village_name = decision.village_name
                if decision.gold is not None:
                    self.stats.gold = decision.gold
                if decision.elixir is not None:
                    self.stats.elixir = decision.elixir
                if decision.dark_elixir is not None:
                    self.stats.dark_elixir = decision.dark_elixir
                if decision.builders_free is not None:
                    self.stats.builders_free = decision.builders_free
                self.stats.last_observation = decision.observation or "-"

                annotated = annotate_preview(frame, decision)
                if self.on_frame:
                    self.on_frame(annotated, decision)

                act = decision.action
                self._emit_log(
                    "AI",
                    f"Screen={decision.screen} | {decision.observation} | "
                    f"Next={act.type} ({act.category}): {act.reason} [{decision.latency_ms} ms]",
                )

                self._handle_action(win_info, decision, auto_cfg)
                self._emit_stats()
                self._sleep_interruptible(interval)
        finally:
            self.stats.running = False
            self.stats.paused = False
            self.stats.screen_state = "Idle"
            self._emit_log("INFO", "Bot stopped.")
            self._emit_state()
            self._emit_stats()

    def _handle_action(self, win_info, decision: AIDecision, auto_cfg: Dict[str, Any]) -> None:
        act = decision.action
        if act.type in ("wait", "none", ""):
            self.stats.last_action_text = f"Wait: {act.reason or 'no action needed'}"
            return

        if not self._is_category_allowed(act.category, auto_cfg):
            msg = f"Blocked '{act.category}' action (switch is OFF): {act.reason}"
            self.stats.last_action_text = msg
            self._emit_log("WARN", msg)
            return

        dry_run = bool(auto_cfg.get("dry_run", True))
        focus = bool(auto_cfg.get("focus_before_click", True))
        delay = float(auto_cfg.get("action_delay_sec", 0.4))

        if act.type == "click" and act.x_norm is not None and act.y_norm is not None:
            desc = f"click ({act.x_norm:.3f}, {act.y_norm:.3f}) — {act.reason}"
            if dry_run:
                self.stats.actions_simulated += 1
                self.stats.last_action_text = f"[DRY-RUN] {desc}"
                self._emit_log("ACTION", f"[DRY-RUN] Would {desc}")
            else:
                sx, sy = click_norm(win_info, act.x_norm, act.y_norm, focus=focus)
                self.stats.actions_executed += 1
                self.stats.last_action_text = f"Clicked ({sx}, {sy}) — {act.reason}"
                self._emit_log("ACTION", f"Executed {desc} at desktop ({sx}, {sy})")
                time.sleep(max(0.05, delay))
            self.stats.recent_history.append(desc)

        elif (
            act.type == "drag"
            and act.x_norm is not None
            and act.y_norm is not None
            and act.x2_norm is not None
            and act.y2_norm is not None
        ):
            desc = (
                f"drag ({act.x_norm:.2f},{act.y_norm:.2f})->({act.x2_norm:.2f},{act.y2_norm:.2f})"
                f" — {act.reason}"
            )
            if dry_run:
                self.stats.actions_simulated += 1
                self.stats.last_action_text = f"[DRY-RUN] {desc}"
                self._emit_log("ACTION", f"[DRY-RUN] Would {desc}")
            else:
                drag_norm(win_info, act.x_norm, act.y_norm, act.x2_norm, act.y2_norm, focus=focus)
                self.stats.actions_executed += 1
                self.stats.last_action_text = f"Dragged — {act.reason}"
                self._emit_log("ACTION", f"Executed {desc}")
                time.sleep(max(0.05, delay))
            self.stats.recent_history.append(desc)

        elif act.type == "key" and act.key:
            desc = f"key '{act.key}' — {act.reason}"
            if dry_run:
                self.stats.actions_simulated += 1
                self.stats.last_action_text = f"[DRY-RUN] {desc}"
                self._emit_log("ACTION", f"[DRY-RUN] Would press {desc}")
            else:
                ok = press_key(win_info, act.key, focus=focus)
                if ok:
                    self.stats.actions_executed += 1
                    self.stats.last_action_text = f"Pressed {act.key} — {act.reason}"
                    self._emit_log("ACTION", f"Pressed {desc}")
                else:
                    self._emit_log("WARN", f"Unsupported key '{act.key}'")
            self.stats.recent_history.append(desc)

        if len(self.stats.recent_history) > 20:
            self.stats.recent_history = self.stats.recent_history[-20:]

    def _sleep_interruptible(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end and not self._stop_event.is_set():
            time.sleep(0.15)
