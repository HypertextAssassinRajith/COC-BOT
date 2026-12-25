"""Background AI Vision Bot engine with multi-action batching, grid preview, and zoom control."""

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

from ai_client import AIDecision, BotAction, OpenAIVisionClient, draw_coordinate_grid
from capture import (
    capture_window,
    check_corner_failsafe,
    click_norm,
    deploy_line_norm,
    drag_norm,
    hold_norm,
    press_key,
    scroll_norm,
    zoom_out_village,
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


def _draw_step_badge(img: np.ndarray, x: int, y: int, text: str, bg=(92, 59, 255)) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    h, w = img.shape[:2]
    bx = max(4, min(w - tw - 12, x + 12))
    by = max(th + 8, min(h - 6, y - 10))
    cv2.rectangle(img, (bx - 4, by - th - 5), (bx + tw + 5, by + 4), bg, -1)
    cv2.putText(img, text, (bx, by), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def annotate_preview(
    frame_bgr: np.ndarray,
    decision: Optional[AIDecision],
    show_grid: bool = False,
    grid_divisions: int = 10,
) -> np.ndarray:
    """Draw coordinate grid (optional) and numbered AI action overlays on a screenshot copy."""
    vis = draw_coordinate_grid(frame_bgr, divisions=grid_divisions) if show_grid else frame_bgr.copy()
    if not decision or not decision.actions:
        return vis

    h, w = vis.shape[:2]
    crimson = (92, 59, 255)  # #FF3B5C in BGR
    gold = (56, 185, 255)    # #FFB938 in BGR
    cyan = (255, 194, 76)    # #4CC2FF in BGR
    emerald = (154, 211, 34) # #22D39A in BGR

    for idx, act in enumerate(decision.actions, start=1):
        if act.type == "click" and act.x_norm is not None and act.y_norm is not None:
            px = int(round(act.x_norm * (w - 1)))
            py = int(round(act.y_norm * (h - 1)))
            cv2.circle(vis, (px, py), 22, crimson, 3, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 5, gold, -1, cv2.LINE_AA)
            cv2.line(vis, (px - 30, py), (px + 30, py), crimson, 2)
            cv2.line(vis, (px, py - 30), (px, py + 30), crimson, 2)
            lbl = f"{idx}" if act.count <= 1 else f"{idx} (x{act.count})"
            _draw_step_badge(vis, px, py, lbl, bg=crimson)

        elif act.type == "hold" and act.x_norm is not None and act.y_norm is not None:
            px = int(round(act.x_norm * (w - 1)))
            py = int(round(act.y_norm * (h - 1)))
            cv2.circle(vis, (px, py), 28, gold, 3, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 16, crimson, 3, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 5, gold, -1, cv2.LINE_AA)
            _draw_step_badge(vis, px, py, f"{idx} HOLD {act.duration_sec:.1f}s", bg=(40, 120, 210))

        elif (
            act.type == "deploy_line"
            and act.x_norm is not None
            and act.y_norm is not None
            and act.x2_norm is not None
            and act.y2_norm is not None
        ):
            p1 = (int(round(act.x_norm * (w - 1))), int(round(act.y_norm * (h - 1))))
            p2 = (int(round(act.x2_norm * (w - 1))), int(round(act.y2_norm * (h - 1))))
            cv2.line(vis, p1, p2, emerald, 3, cv2.LINE_AA)
            taps = max(2, min(25, act.count))
            for i in range(taps):
                t = i / float(taps - 1)
                cx = int(round(p1[0] + (p2[0] - p1[0]) * t))
                cy = int(round(p1[1] + (p2[1] - p1[1]) * t))
                cv2.circle(vis, (cx, cy), 6, gold, -1, cv2.LINE_AA)
                cv2.circle(vis, (cx, cy), 8, crimson, 2, cv2.LINE_AA)
            _draw_step_badge(vis, p1[0], p1[1], f"{idx} LINE x{taps}", bg=(40, 145, 70))

        elif (
            act.type == "drag"
            and act.x_norm is not None
            and act.y_norm is not None
            and act.x2_norm is not None
            and act.y2_norm is not None
        ):
            p1 = (int(round(act.x_norm * (w - 1))), int(round(act.y_norm * (h - 1))))
            p2 = (int(round(act.x2_norm * (w - 1))), int(round(act.y2_norm * (h - 1))))
            cv2.arrowedLine(vis, p1, p2, cyan, 4, tipLength=0.18)
            _draw_step_badge(vis, p1[0], p1[1], f"{idx} DRAG", bg=(180, 110, 30))

        elif act.type == "scroll":
            px = int(round((act.x_norm if act.x_norm is not None else 0.5) * (w - 1)))
            py = int(round((act.y_norm if act.y_norm is not None else 0.5) * (h - 1)))
            direction = "ZOOM -" if act.delta < 0 else "ZOOM +"
            cv2.circle(vis, (px, py), 24, cyan, 3, cv2.LINE_AA)
            _draw_step_badge(vis, px, py, f"{idx} {direction} x{act.repeats}", bg=(170, 110, 20))

    return vis


class BotEngine:
    """Runs the capture -> AI vision -> batched Win32 action loop in a worker thread."""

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

        self._emit_log(
            "INFO",
            f"Starting COC AI Bot | Model: {model} | Grid: {ai_cfg.get('coordinate_grid', True)} | "
            f"Max batch: {ai_cfg.get('max_batch_actions', 8)} | Endpoint: {base_url}",
        )
        if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
            self._emit_log("WARN", "API key is empty — remote endpoints will reject requests unless configured.")

        client = OpenAIVisionClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout,
        )

        did_startup_zoom = False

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

                # Optional auto zoom-out once at session start (in live mode)
                if not did_startup_zoom:
                    did_startup_zoom = True
                    if auto_cfg.get("auto_zoom_out", True) and not auto_cfg.get("dry_run", True):
                        notches = int(auto_cfg.get("zoom_notches", 12))
                        zoom_out_village(
                            win_info,
                            notches=notches,
                            focus=bool(auto_cfg.get("focus_before_click", True)),
                        )
                        self._emit_log("ACTION", f"Startup auto zoom-out ({notches} wheel notches).")
                        self._sleep_interruptible(0.5)
                        frame, win_info, status_msg = capture_window(window_title)
                        if frame is None or win_info is None:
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

                annotated = annotate_preview(
                    frame,
                    decision,
                    show_grid=bool(ai_cfg.get("coordinate_grid", True)),
                    grid_divisions=int(ai_cfg.get("grid_divisions", 10)),
                )
                if self.on_frame:
                    self.on_frame(annotated, decision)

                batch_summary = " -> ".join(
                    f"{i}. {a.type}({a.category})" for i, a in enumerate(decision.actions, start=1)
                )
                self._emit_log(
                    "AI",
                    f"Screen={decision.screen} | {decision.observation} | "
                    f"Batch({len(decision.actions)}): {batch_summary} [{decision.latency_ms} ms]",
                )

                aborted = self._handle_batch(win_info, decision, auto_cfg)
                self._emit_stats()
                if aborted:
                    break
                self._sleep_interruptible(interval)
        finally:
            self.stats.running = False
            self.stats.paused = False
            self.stats.screen_state = "Idle"
            self._emit_log("INFO", "Bot stopped.")
            self._emit_state()
            self._emit_stats()

    def _handle_batch(self, win_info, decision: AIDecision, auto_cfg: Dict[str, Any]) -> bool:
        """Execute every allowed action in decision.actions. Returns True if session must stop."""
        max_actions = int(auto_cfg.get("max_actions_per_session", 0))
        summaries: List[str] = []

        for idx, act in enumerate(decision.actions, start=1):
            if self._stop_event.is_set():
                return True
            while self._pause_event.is_set() and not self._stop_event.is_set():
                time.sleep(0.2)
            if self._stop_event.is_set():
                return True

            if auto_cfg.get("corner_failsafe", True) and check_corner_failsafe():
                self._emit_log("WARN", "Failsafe triggered mid-batch (mouse in top-left corner). Stopping bot.")
                return True

            if max_actions > 0 and self.stats.actions_executed >= max_actions:
                self._emit_log("INFO", f"Reached max actions per session ({max_actions}) mid-batch. Stopping.")
                return True

            step_summary = self._execute_single_action(idx, len(decision.actions), win_info, act, auto_cfg)
            if step_summary:
                summaries.append(step_summary)

        if summaries:
            self.stats.last_action_text = " | ".join(summaries[-3:])
        return False

    def _execute_single_action(
        self,
        step_idx: int,
        batch_len: int,
        win_info,
        act: BotAction,
        auto_cfg: Dict[str, Any],
    ) -> str:
        prefix = f"[{step_idx}/{batch_len}]" if batch_len > 1 else ""
        if act.type in ("wait", "none", ""):
            if act.type == "wait" and act.duration_sec > 0 and batch_len > 1:
                self._sleep_interruptible(min(3.0, act.duration_sec))
            return f"{prefix} Wait: {act.reason or 'no action'}".strip()

        if not self._is_category_allowed(act.category, auto_cfg):
            msg = f"{prefix} Blocked '{act.category}' (switch OFF): {act.reason}".strip()
            self._emit_log("WARN", msg)
            return msg

        dry_run = bool(auto_cfg.get("dry_run", True))
        focus = bool(auto_cfg.get("focus_before_click", True))
        base_delay = float(auto_cfg.get("action_delay_sec", 0.35))
        post_wait = (act.wait_after_ms / 1000.0) if act.wait_after_ms > 0 else base_delay

        desc = ""
        executed_label = ""

        if act.type == "click" and act.x_norm is not None and act.y_norm is not None:
            cnt_txt = f" x{act.count}" if act.count > 1 else ""
            desc = f"click{cnt_txt} ({act.x_norm:.3f}, {act.y_norm:.3f}) — {act.reason}"
            if dry_run:
                self.stats.actions_simulated += 1
                self._emit_log("ACTION", f"{prefix} [DRY-RUN] Would {desc}".strip())
                executed_label = f"[DRY-RUN] {desc}"
            else:
                sx, sy = click_norm(win_info, act.x_norm, act.y_norm, focus=focus, count=act.count)
                self.stats.actions_executed += 1
                self._emit_log("ACTION", f"{prefix} Executed {desc} at ({sx}, {sy})".strip())
                executed_label = f"Click{cnt_txt} ({sx},{sy}) — {act.reason}"
                self._sleep_interruptible(max(0.05, post_wait))

        elif act.type == "hold" and act.x_norm is not None and act.y_norm is not None:
            desc = f"hold {act.duration_sec:.1f}s at ({act.x_norm:.3f}, {act.y_norm:.3f}) — {act.reason}"
            if dry_run:
                self.stats.actions_simulated += 1
                self._emit_log("ACTION", f"{prefix} [DRY-RUN] Would {desc}".strip())
                executed_label = f"[DRY-RUN] {desc}"
            else:
                sx, sy = hold_norm(win_info, act.x_norm, act.y_norm, duration=act.duration_sec, focus=focus)
                self.stats.actions_executed += 1
                self._emit_log("ACTION", f"{prefix} Executed {desc} at ({sx}, {sy})".strip())
                executed_label = f"Hold {act.duration_sec:.1f}s ({sx},{sy}) — {act.reason}"
                self._sleep_interruptible(max(0.05, post_wait))

        elif (
            act.type == "deploy_line"
            and act.x_norm is not None
            and act.y_norm is not None
            and act.x2_norm is not None
            and act.y2_norm is not None
        ):
            taps = max(2, min(25, act.count))
            desc = (
                f"deploy_line x{taps} ({act.x_norm:.2f},{act.y_norm:.2f})->"
                f"({act.x2_norm:.2f},{act.y2_norm:.2f}) — {act.reason}"
            )
            if dry_run:
                self.stats.actions_simulated += 1
                self._emit_log("ACTION", f"{prefix} [DRY-RUN] Would {desc}".strip())
                executed_label = f"[DRY-RUN] {desc}"
            else:
                deploy_line_norm(
                    win_info,
                    act.x_norm,
                    act.y_norm,
                    act.x2_norm,
                    act.y2_norm,
                    count=taps,
                    focus=focus,
                )
                self.stats.actions_executed += 1
                self._emit_log("ACTION", f"{prefix} Executed {desc}".strip())
                executed_label = f"Line x{taps} — {act.reason}"
                self._sleep_interruptible(max(0.05, post_wait))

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
                self._emit_log("ACTION", f"{prefix} [DRY-RUN] Would {desc}".strip())
                executed_label = f"[DRY-RUN] {desc}"
            else:
                drag_norm(
                    win_info,
                    act.x_norm,
                    act.y_norm,
                    act.x2_norm,
                    act.y2_norm,
                    duration=act.duration_sec,
                    focus=focus,
                )
                self.stats.actions_executed += 1
                self._emit_log("ACTION", f"{prefix} Executed {desc}".strip())
                executed_label = f"Drag — {act.reason}"
                self._sleep_interruptible(max(0.05, post_wait))

        elif act.type == "scroll":
            xn = act.x_norm if act.x_norm is not None else 0.5
            yn = act.y_norm if act.y_norm is not None else 0.5
            direction = "zoom out" if act.delta < 0 else "zoom in"
            desc = f"scroll ({direction} x{act.repeats}) at ({xn:.2f}, {yn:.2f}) — {act.reason}"
            if dry_run:
                self.stats.actions_simulated += 1
                self._emit_log("ACTION", f"{prefix} [DRY-RUN] Would {desc}".strip())
                executed_label = f"[DRY-RUN] {desc}"
            else:
                scroll_norm(win_info, xn, yn, delta=act.delta, repeats=act.repeats, focus=focus)
                self.stats.actions_executed += 1
                self._emit_log("ACTION", f"{prefix} Executed {desc}".strip())
                executed_label = f"Scroll ({direction} x{act.repeats})"
                self._sleep_interruptible(max(0.05, post_wait))

        elif act.type == "key" and act.key:
            desc = f"key '{act.key}' — {act.reason}"
            if dry_run:
                self.stats.actions_simulated += 1
                self._emit_log("ACTION", f"{prefix} [DRY-RUN] Would press {desc}".strip())
                executed_label = f"[DRY-RUN] {desc}"
            else:
                ok = press_key(win_info, act.key, focus=focus)
                if ok:
                    self.stats.actions_executed += 1
                    self._emit_log("ACTION", f"{prefix} Pressed {desc}".strip())
                    executed_label = f"Key '{act.key}'"
                    self._sleep_interruptible(max(0.05, post_wait))
                else:
                    self._emit_log("WARN", f"{prefix} Unsupported key '{act.key}'".strip())

        if desc:
            self.stats.recent_history.append(desc)
            if len(self.stats.recent_history) > 20:
                self.stats.recent_history = self.stats.recent_history[-20:]

        return f"{prefix} {executed_label}".strip() if executed_label else ""

    def _sleep_interruptible(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end and not self._stop_event.is_set():
            time.sleep(min(0.12, max(0.02, end - time.time())))
