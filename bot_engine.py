"""Background AI Vision Bot engine with multi-action batching, grid preview, and zoom control."""

from __future__ import annotations

import copy
import datetime
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ai_client import AIDecision, BotAction, OpenAIVisionClient, draw_coordinate_grid
from capture import (
    capture_window,
    check_corner_failsafe,
    click_norm,
    deploy_line_norm,
    drag_norm,
    get_cursor_pos,
    hold_norm,
    press_key,
    scroll_norm,
    zoom_out_village,
)
from discord_notifier import (
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_SUCCESS,
    COLOR_WARNING,
    DiscordNotifier,
)
from memory_store import MemoryStore

LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")


@dataclass
class SessionStats:
    running: bool = False
    paused: bool = False
    started_at: float = 0.0
    cycles: int = 0
    calls_saved: int = 0
    actions_executed: int = 0
    actions_simulated: int = 0
    recoveries: int = 0
    bases_skipped: int = 0
    attacks_started: int = 0
    stars_0: int = 0
    stars_1: int = 0
    stars_2: int = 0
    stars_3: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    last_latency_ms: int = 0
    screen_state: str = "Idle"
    village_name: str = ""
    gold: Optional[int] = None
    elixir: Optional[int] = None
    dark_elixir: Optional[int] = None
    gold_gained: int = 0
    elixir_gained: int = 0
    dark_elixir_gained: int = 0
    builders_free: Optional[int] = None
    on_break: bool = False
    break_remaining_sec: int = 0
    next_break_in_sec: int = 0
    user_mouse_paused: bool = False
    last_enemy_loot: str = ""
    last_observation: str = "Waiting to start..."
    last_action_text: str = "-"
    capture_method: str = "-"
    window_status: str = "Not checked"
    recent_history: List[str] = field(default_factory=list)


def is_within_active_hours(start_hour: int, end_hour: int, current_hour: int) -> bool:
    """Return True if current_hour (0..23) falls within [start_hour, end_hour)."""
    s = int(start_hour) % 24
    e = int(end_hour) % 24
    h = int(current_hour) % 24
    if s == e:
        return True
    if s < e:
        return s <= h < e
    return h >= s or h < e


def calculate_api_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    """Estimate API spend in USD from token usage and per-1M pricing."""
    p = max(0, int(prompt_tokens))
    c = max(0, int(completion_tokens))
    if p == 0 and c == 0 and total_tokens > 0:
        p = int(total_tokens)
    return (p * float(input_cost_per_1m) + c * float(output_cost_per_1m)) / 1_000_000.0


def frame_fingerprint(frame_bgr: np.ndarray) -> np.ndarray:
    """Create a tiny 160x90 grayscale float32 thumbnail for fast frame-diff checks."""
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def compute_frame_diff(fp_a: Optional[np.ndarray], fp_b: Optional[np.ndarray]) -> float:
    """Return mean absolute pixel difference (0..255) between two fingerprints."""
    if fp_a is None or fp_b is None or fp_a.shape != fp_b.shape:
        return 255.0
    return float(np.mean(np.abs(fp_a - fp_b)))


def _action_signature(act: BotAction) -> Optional[tuple]:
    """Coarse signature for detecting repeated stuck clicks/actions."""
    if act.type in ("wait", "none", ""):
        return None
    if act.x_norm is not None and act.y_norm is not None:
        return (act.type, round(act.x_norm / 0.03), round(act.y_norm / 0.03))
    return (act.type, act.key, act.delta)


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
        self._last_bot_cursor: Optional[Tuple[int, int]] = None
        self._last_frame: Optional[np.ndarray] = None
        self.notifier = DiscordNotifier()
        self.memory = MemoryStore()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def update_config(self, cfg: Dict[str, Any]) -> None:
        with self._cfg_lock:
            self._cfg = copy.deepcopy(cfg)
            self.notifier.update_config(self._cfg.get("discord", {}))

    def get_last_frame(self) -> Optional[np.ndarray]:
        return self._last_frame.copy() if self._last_frame is not None else None

    def _notify_discord(
        self,
        event_key: str,
        title: str,
        description: str = "",
        color: int = COLOR_INFO,
        fields: Optional[List[Tuple[str, str, bool]]] = None,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> None:
        cfg = self._get_config()
        d_cfg = cfg.get("discord", {})
        if not d_cfg.get("enabled", False):
            return
        if event_key and not d_cfg.get(event_key, True):
            return
        self.notifier.update_config(d_cfg)
        self.notifier.send_embed_async(
            title=title,
            description=description,
            color=color,
            fields=fields,
            frame_bgr=frame_bgr,
            on_error=lambda err: self._emit_log("WARN", err),
        )

    def _summary_fields(self) -> List[Tuple[str, str, bool]]:
        st = self.stats
        elapsed = max(0, int(time.time() - st.started_at)) if st.started_at > 0 else 0
        hrs, rem = divmod(elapsed, 3600)
        mins, secs = divmod(rem, 60)
        elapsed_hr = max(1.0 / 3600.0, elapsed / 3600.0)
        gold_txt = f"{st.gold:,}" if st.gold is not None else "—"
        if st.gold_gained > 0:
            gold_txt += f" (+{st.gold_gained:,} | {int(st.gold_gained / elapsed_hr):,}/hr)"
        elix_txt = f"{st.elixir:,}" if st.elixir is not None else "—"
        if st.elixir_gained > 0:
            elix_txt += f" (+{st.elixir_gained:,} | {int(st.elixir_gained / elapsed_hr):,}/hr)"
        de_txt = f"{st.dark_elixir:,}" if st.dark_elixir is not None else "—"
        if st.dark_elixir_gained > 0:
            de_txt += f" (+{st.dark_elixir_gained:,})"
        return [
            ("Runtime", f"{hrs:02d}:{mins:02d}:{secs:02d}", True),
            ("AI Cycles", f"{st.cycles} ({st.calls_saved} saved · ${st.estimated_cost_usd:.4f})", True),
            ("Actions", f"{st.actions_executed} live / {st.actions_simulated} dry-run", True),
            ("Gold", gold_txt, True),
            ("Elixir", elix_txt, True),
            ("Dark Elixir", de_txt, True),
            ("Stars (0★/1★/2★/3★)", f"{st.stars_0} / {st.stars_1} / {st.stars_2} / {st.stars_3}", True),
            ("Screen", st.screen_state, True),
        ]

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
        self._last_bot_cursor = None
        self._last_frame = None
        last_fp: Optional[np.ndarray] = None
        last_was_idle_wait = False
        consecutive_skips = 0
        last_sig: Optional[tuple] = None
        stuck_repeat_count = 0
        consecutive_next_skips = 0
        consecutive_ai_errors = 0
        was_in_battle = False
        current_battle_max_stars = 0
        current_battle_max_pct: Optional[int] = None
        current_battle_th: Optional[int] = None
        current_offer_gold: Optional[int] = None
        current_offer_elixir: Optional[int] = None
        current_offer_de: Optional[int] = None
        current_battle_actions: List[str] = []
        current_battle_obs = ""
        current_battle_searches = 0
        last_live_click_for_landmark: Optional[Tuple[str, str, float, float]] = None
        prev_home_gold: Optional[int] = None
        prev_home_elixir: Optional[int] = None
        prev_home_de: Optional[int] = None

        sched0 = cfg.get("schedule", {})
        next_break_at = self._compute_next_break_time(sched0)
        last_summary_at = time.time()

        mode_label = "Dry-Run (Observe-Only)" if cfg.get("automation", {}).get("dry_run", True) else "Live Control"
        self._notify_discord(
            "notify_start_stop",
            "COC AI Bot Started",
            f"Running **{model}** on Google Play Games for PC.",
            color=COLOR_SUCCESS,
            fields=[
                ("Mode", mode_label, True),
                ("Village", cfg.get("village_name", "—") or "—", True),
                ("Grid / Batch", f"{ai_cfg.get('coordinate_grid', True)} / max {ai_cfg.get('max_batch_actions', 8)}", True),
            ],
        )

        try:
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.25)
                    continue

                cfg = self._get_config()
                auto_cfg = cfg.get("automation", {})
                ai_cfg = cfg.get("ai", {})
                atk_cfg = cfg.get("attack", {})
                rec_cfg = cfg.get("recovery", {})
                sched_cfg = cfg.get("schedule", {})
                disc_cfg = cfg.get("discord", {})
                window_title = cfg.get("window_title", "Clash of Clans")
                interval = max(1.0, float(ai_cfg.get("cycle_interval_sec", 4.0)))
                max_actions = int(auto_cfg.get("max_actions_per_session", 0))

                # Periodic Discord session summary
                sum_min = int(disc_cfg.get("summary_interval_min", 30))
                if sum_min > 0 and (time.time() - last_summary_at) >= sum_min * 60:
                    last_summary_at = time.time()
                    self._notify_discord(
                        "",
                        "Periodic Session Summary",
                        f"Status: **{self.stats.screen_state}** — {self.stats.last_observation}",
                        color=COLOR_INFO,
                        fields=self._summary_fields(),
                        frame_bgr=self._last_frame,
                    )

                if auto_cfg.get("corner_failsafe", True) and check_corner_failsafe():
                    self._emit_log("WARN", "Failsafe triggered (mouse in top-left corner). Stopping bot.")
                    self._notify_discord(
                        "notify_errors",
                        "Emergency Failsafe Triggered",
                        "Mouse reached top-left corner `(0, 0)`. Bot stopped safely.",
                        color=COLOR_DANGER,
                    )
                    break

                # Session runtime auto-stop limit
                stop_after_min = int(sched_cfg.get("stop_after_minutes", 0))
                if stop_after_min > 0 and (time.time() - self.stats.started_at) >= stop_after_min * 60:
                    self._emit_log("INFO", f"Reached scheduled session duration ({stop_after_min} min). Stopping bot.")
                    break

                # Active hours gate
                if sched_cfg.get("active_hours_enabled", False):
                    now_h = datetime.datetime.now().hour
                    s_h = int(sched_cfg.get("active_start_hour", 8))
                    e_h = int(sched_cfg.get("active_end_hour", 23))
                    if not is_within_active_hours(s_h, e_h, now_h):
                        self.stats.on_break = True
                        self.stats.screen_state = f"Outside active hours ({s_h:02d}:00-{e_h:02d}:00)"
                        self.stats.last_observation = "Waiting for active hours window..."
                        self._emit_stats()
                        self._sleep_interruptible(15.0)
                        continue
                    self.stats.on_break = False

                # Break scheduler
                if sched_cfg.get("breaks_enabled", False):
                    if next_break_at <= 0:
                        next_break_at = self._compute_next_break_time(sched_cfg)
                    remaining_work = int(max(0, next_break_at - time.time()))
                    self.stats.next_break_in_sec = remaining_work
                    if remaining_work <= 0:
                        self._run_scheduled_break(sched_cfg)
                        if self._stop_event.is_set():
                            break
                        next_break_at = self._compute_next_break_time(sched_cfg)
                        self._last_bot_cursor = None
                        continue
                else:
                    self.stats.next_break_in_sec = 0
                    next_break_at = 0.0

                # Pause if user moved the mouse (live mode only)
                if not auto_cfg.get("dry_run", True) and auto_cfg.get("pause_on_user_mouse", True):
                    if self._check_and_wait_for_user_mouse(auto_cfg):
                        if self._stop_event.is_set():
                            break
                        continue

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
                            human_like=bool(auto_cfg.get("human_mouse", True)),
                        )
                        self._last_bot_cursor = get_cursor_pos()
                        self._emit_log("ACTION", f"Startup auto zoom-out ({notches} wheel notches).")
                        self._sleep_interruptible(0.5)
                        frame, win_info, status_msg = capture_window(window_title)
                        if frame is None or win_info is None:
                            continue

                self.stats.capture_method = status_msg
                self.stats.window_status = f"{win_info.title} ({win_info.width}x{win_info.height})"

                # Token-saving frame diff check
                cur_fp = frame_fingerprint(frame)
                diff_score = compute_frame_diff(last_fp, cur_fp)
                skip_enabled = bool(ai_cfg.get("skip_unchanged_frames", True))
                diff_thresh = float(ai_cfg.get("frame_diff_threshold", 1.5))
                max_skips = max(1, int(ai_cfg.get("max_skipped_cycles", 5)))

                if (
                    skip_enabled
                    and last_fp is not None
                    and last_was_idle_wait
                    and diff_score < diff_thresh
                    and consecutive_skips < max_skips
                ):
                    consecutive_skips += 1
                    self.stats.calls_saved += 1
                    self.stats.last_observation = (
                        f"Screen unchanged (diff {diff_score:.2f} < {diff_thresh:.1f}) — "
                        f"saved API call ({consecutive_skips}/{max_skips})"
                    )
                    if consecutive_skips == 1 or consecutive_skips == max_skips:
                        self._emit_log(
                            "INFO",
                            f"Token saver: frame unchanged (diff={diff_score:.2f}), skipped AI call "
                            f"({consecutive_skips}/{max_skips}). Total saved: {self.stats.calls_saved}",
                        )
                    self._emit_stats()
                    self._sleep_interruptible(interval)
                    continue

                consecutive_skips = 0
                prev_diff_for_stuck = diff_score
                last_fp = cur_fp

                mem_cfg = cfg.get("memory", {})
                mem_enabled = bool(mem_cfg.get("enabled", True))

                # Spatial memory: if the previous live click caused a clear visual change, remember it
                if mem_enabled and last_live_click_for_landmark is not None and prev_diff_for_stuck >= 3.5:
                    lm_screen, lm_label, lm_x, lm_y = last_live_click_for_landmark
                    self.memory.record_landmark_success(lm_screen, lm_label, lm_x, lm_y)
                last_live_click_for_landmark = None

                mem_context = self.memory.build_prompt_context(cfg) if mem_enabled else ""

                try:
                    decision = client.analyze_screen(
                        frame,
                        cfg,
                        self.stats.recent_history,
                        memory_context=mem_context,
                    )
                    consecutive_ai_errors = 0
                except Exception as exc:
                    self.stats.errors += 1
                    consecutive_ai_errors += 1
                    self.stats.last_observation = f"AI error: {exc}"
                    self._emit_log("ERROR", f"AI request failed: {exc}")
                    if consecutive_ai_errors in (3, 10):
                        self._notify_discord(
                            "notify_errors",
                            f"AI API Error Alert ({consecutive_ai_errors} in a row)",
                            f"```{str(exc)[:600]}```",
                            color=COLOR_DANGER,
                        )
                    self._emit_stats()
                    self._sleep_interruptible(interval)
                    continue

                self.stats.cycles += 1
                self.stats.last_latency_ms = decision.latency_ms
                self.stats.prompt_tokens += decision.prompt_tokens
                self.stats.completion_tokens += decision.completion_tokens
                self.stats.total_tokens += decision.tokens_used
                self.stats.estimated_cost_usd = calculate_api_cost_usd(
                    self.stats.prompt_tokens,
                    self.stats.completion_tokens,
                    self.stats.total_tokens,
                    float(ai_cfg.get("input_cost_per_1m", 0.15)),
                    float(ai_cfg.get("output_cost_per_1m", 0.60)),
                )
                self.stats.screen_state = decision.screen
                if decision.village_name:
                    self.stats.village_name = decision.village_name
                if decision.gold is not None:
                    if decision.screen == "home_village":
                        if prev_home_gold is not None and decision.gold > prev_home_gold:
                            self.stats.gold_gained += decision.gold - prev_home_gold
                        prev_home_gold = decision.gold
                    self.stats.gold = decision.gold
                if decision.elixir is not None:
                    if decision.screen == "home_village":
                        if prev_home_elixir is not None and decision.elixir > prev_home_elixir:
                            self.stats.elixir_gained += decision.elixir - prev_home_elixir
                        prev_home_elixir = decision.elixir
                    self.stats.elixir = decision.elixir
                if decision.dark_elixir is not None:
                    if decision.screen == "home_village":
                        if prev_home_de is not None and decision.dark_elixir > prev_home_de:
                            self.stats.dark_elixir_gained += decision.dark_elixir - prev_home_de
                        prev_home_de = decision.dark_elixir
                    self.stats.dark_elixir = decision.dark_elixir
                if decision.builders_free is not None:
                    self.stats.builders_free = decision.builders_free
                if (
                    decision.enemy_gold is not None
                    or decision.enemy_elixir is not None
                    or decision.enemy_dark_elixir is not None
                ):
                    if decision.enemy_gold is not None:
                        current_offer_gold = decision.enemy_gold
                    if decision.enemy_elixir is not None:
                        current_offer_elixir = decision.enemy_elixir
                    if decision.enemy_dark_elixir is not None:
                        current_offer_de = decision.enemy_dark_elixir
                    eg = f"{decision.enemy_gold:,}" if decision.enemy_gold is not None else "—"
                    ee = f"{decision.enemy_elixir:,}" if decision.enemy_elixir is not None else "—"
                    ed = f"{decision.enemy_dark_elixir:,}" if decision.enemy_dark_elixir is not None else "—"
                    th_part = f" TH{decision.enemy_th}" if decision.enemy_th else ""
                    self.stats.last_enemy_loot = f"G:{eg} E:{ee} DE:{ed}{th_part}"
                if decision.enemy_th is not None:
                    current_battle_th = decision.enemy_th
                self.stats.last_observation = decision.observation or "-"

                annotated = annotate_preview(
                    frame,
                    decision,
                    show_grid=bool(ai_cfg.get("coordinate_grid", True)),
                    grid_divisions=int(ai_cfg.get("grid_divisions", 10)),
                )
                self._last_frame = annotated
                if self.on_frame:
                    self.on_frame(annotated, decision)

                # Track battle / Stars per attack / Self-Learning Memory recording
                if decision.screen == "battle":
                    if not was_in_battle:
                        self.stats.attacks_started += 1
                        was_in_battle = True
                        current_battle_max_stars = 0
                        current_battle_max_pct = None
                        current_battle_actions = []
                        current_battle_obs = decision.observation or ""
                        current_battle_searches = consecutive_next_skips
                        self._notify_discord(
                            "notify_battles",
                            f"Attack Started (#{self.stats.attacks_started})",
                            decision.observation or "Deploying army in multiplayer battle.",
                            color=COLOR_WARNING,
                            fields=[("Enemy Loot", self.stats.last_enemy_loot or "—", True)],
                            frame_bgr=annotated,
                        )
                    if decision.battle_stars is not None:
                        current_battle_max_stars = max(
                            current_battle_max_stars,
                            max(0, min(3, int(decision.battle_stars))),
                        )
                    if decision.battle_percent is not None:
                        current_battle_max_pct = max(
                            current_battle_max_pct or 0,
                            max(0, min(100, int(decision.battle_percent))),
                        )
                    for a in decision.actions:
                        if a.type not in ("wait", "none", ""):
                            current_battle_actions.append(f"{a.type}:{a.reason or a.category}")
                    consecutive_next_skips = 0
                else:
                    if was_in_battle:
                        if current_battle_max_stars == 0:
                            self.stats.stars_0 += 1
                        elif current_battle_max_stars == 1:
                            self.stats.stars_1 += 1
                        elif current_battle_max_stars == 2:
                            self.stats.stars_2 += 1
                        else:
                            self.stats.stars_3 += 1
                        self._emit_log(
                            "INFO",
                            f"Battle finished: recorded {current_battle_max_stars} star(s).",
                        )
                        strat_name = str(atk_cfg.get("strategy", "50% Loot Maxxing"))
                        if mem_enabled:
                            rec_entry = self.memory.record_attack(
                                strategy=strat_name,
                                enemy_th=current_battle_th,
                                stars=current_battle_max_stars,
                                damage_percent=current_battle_max_pct,
                                offer_gold=current_offer_gold,
                                offer_elixir=current_offer_elixir,
                                offer_dark=current_offer_de,
                                searches=current_battle_searches,
                                actions_summary=", ".join(current_battle_actions[:8]),
                                observation=current_battle_obs,
                            )
                            self._emit_log(
                                "INFO",
                                f"[MEMORY] Logged attack ({strat_name} vs TH{current_battle_th or '?'}: "
                                f"{current_battle_max_stars}★, {current_battle_max_pct or 0}%).",
                            )
                            if mem_cfg.get("ai_reflection_enabled", True):
                                self._reflect_async(
                                    client,
                                    "attack",
                                    f"Strategy={strat_name}, Enemy=TH{current_battle_th or '?'}, "
                                    f"Result={current_battle_max_stars} stars / {current_battle_max_pct or '?'}%, "
                                    f"Offered={current_offer_gold}G/{current_offer_elixir}E/{current_offer_de}DE, "
                                    f"Actions={rec_entry['actions_summary']}",
                                )
                        self._notify_discord(
                            "notify_battles",
                            f"Battle Finished — {current_battle_max_stars}★",
                            f"Recorded **{current_battle_max_stars} star(s)** on attack #{self.stats.attacks_started}.",
                            color=COLOR_SUCCESS if current_battle_max_stars > 0 else COLOR_WARNING,
                            fields=[
                                ("Session Stars (0/1/2/3)", f"{self.stats.stars_0} / {self.stats.stars_1} / {self.stats.stars_2} / {self.stats.stars_3}", True),
                                ("Enemy Loot Seen", self.stats.last_enemy_loot or "—", True),
                            ],
                            frame_bgr=annotated,
                        )
                        was_in_battle = False
                        current_battle_max_stars = 0
                        current_battle_max_pct = None
                        current_battle_th = None
                        current_offer_gold = None
                        current_offer_elixir = None
                        current_offer_de = None
                        current_battle_actions = []

                first_act = decision.action
                if decision.screen == "attack_search" and "next" in (first_act.reason or "").lower():
                    self.stats.bases_skipped += 1
                    consecutive_next_skips += 1
                    max_next = max(1, int(atk_cfg.get("max_next_skips", 25)))
                    if consecutive_next_skips >= max_next:
                        self._emit_log(
                            "WARN",
                            f"Reached max Next skips ({max_next}). Advising AI to return home.",
                        )
                        self.stats.recent_history.append(
                            f"[LIMIT] Skipped {consecutive_next_skips} bases in a row — click End Battle / Return Home now."
                        )
                        consecutive_next_skips = 0

                batch_summary = " -> ".join(
                    f"{i}. {a.type}({a.category})" for i, a in enumerate(decision.actions, start=1)
                )
                self._emit_log(
                    "AI",
                    f"Screen={decision.screen} | {decision.observation} | "
                    f"Batch({len(decision.actions)}): {batch_summary} [{decision.latency_ms} ms]",
                )

                # Stuck-loop watchdog: detect repeating the exact same action on an unchanged screen
                cur_sig = _action_signature(first_act)
                if rec_cfg.get("stuck_detection", True) and cur_sig is not None:
                    if cur_sig == last_sig and prev_diff_for_stuck < max(3.0, diff_thresh * 2.0):
                        stuck_repeat_count += 1
                    else:
                        last_sig = cur_sig
                        stuck_repeat_count = 1

                    stuck_limit = max(2, int(rec_cfg.get("stuck_max_repeats", 3)))
                    if stuck_repeat_count >= stuck_limit:
                        self.stats.recoveries += 1
                        self._emit_log(
                            "WARN",
                            f"Stuck-loop detected ({stuck_repeat_count} identical '{first_act.type}' actions "
                            f"with minimal screen change). Running recovery...",
                        )
                        if mem_enabled:
                            self.memory.record_failed_spot(
                                decision.screen,
                                first_act.x_norm,
                                first_act.y_norm,
                                first_act.reason or first_act.type,
                            )
                            if mem_cfg.get("ai_reflection_enabled", True):
                                self._reflect_async(
                                    client,
                                    "recovery",
                                    f"Got stuck on screen={decision.screen} repeating {first_act.type} "
                                    f"at ({first_act.x_norm}, {first_act.y_norm}) for '{first_act.reason}'. "
                                    f"Observation: {decision.observation}",
                                )
                        self._run_stuck_recovery(win_info, first_act, auto_cfg, rec_cfg)
                        stuck_repeat_count = 0
                        last_sig = None
                        last_was_idle_wait = False
                        self._emit_stats()
                        self._sleep_interruptible(interval)
                        continue
                else:
                    last_sig = None
                    stuck_repeat_count = 0

                all_wait = all(a.type in ("wait", "none", "") for a in decision.actions)
                last_was_idle_wait = all_wait

                # Track candidate landmark for spatial memory if live click executes
                if (
                    mem_enabled
                    and not auto_cfg.get("dry_run", True)
                    and first_act.type == "click"
                    and first_act.x_norm is not None
                    and first_act.y_norm is not None
                    and first_act.reason
                ):
                    last_live_click_for_landmark = (
                        decision.screen,
                        first_act.reason,
                        first_act.x_norm,
                        first_act.y_norm,
                    )

                # Log village management events to persistent memory
                if mem_enabled and not auto_cfg.get("dry_run", True):
                    for a in decision.actions:
                        if a.category in ("collect_resources", "auto_upgrade", "claim_rewards", "clan_donations") and a.type != "wait":
                            self.memory.record_village_event(
                                category=a.category,
                                summary=a.reason or a.type,
                                gold=self.stats.gold,
                                elixir=self.stats.elixir,
                                dark_elixir=self.stats.dark_elixir,
                                builders_free=self.stats.builders_free,
                            )
                            break

                aborted = self._handle_batch(win_info, decision, auto_cfg)
                self._emit_stats()
                if aborted:
                    break
                self._sleep_interruptible(interval)
        finally:
            self._notify_discord(
                "notify_start_stop",
                "COC AI Bot Stopped",
                "Session ended. Summary below:",
                color=COLOR_INFO,
                fields=self._summary_fields(),
            )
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
        human_like = bool(auto_cfg.get("human_mouse", True))
        jitter_px = int(auto_cfg.get("click_jitter_px", 4))
        base_delay = float(auto_cfg.get("action_delay_sec", 0.35))
        post_wait = (act.wait_after_ms / 1000.0) if act.wait_after_ms > 0 else base_delay
        if human_like:
            post_wait *= random.uniform(0.85, 1.20)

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
                sx, sy = click_norm(
                    win_info,
                    act.x_norm,
                    act.y_norm,
                    focus=focus,
                    count=act.count,
                    human_like=human_like,
                    jitter_px=jitter_px,
                )
                self._last_bot_cursor = get_cursor_pos()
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
                sx, sy = hold_norm(
                    win_info,
                    act.x_norm,
                    act.y_norm,
                    duration=act.duration_sec,
                    focus=focus,
                    human_like=human_like,
                    jitter_px=jitter_px,
                )
                self._last_bot_cursor = get_cursor_pos()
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
                    human_like=human_like,
                    jitter_px=jitter_px,
                )
                self._last_bot_cursor = get_cursor_pos()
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
                    human_like=human_like,
                    jitter_px=jitter_px,
                )
                self._last_bot_cursor = get_cursor_pos()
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
                scroll_norm(
                    win_info,
                    xn,
                    yn,
                    delta=act.delta,
                    repeats=act.repeats,
                    focus=focus,
                    human_like=human_like,
                )
                self._last_bot_cursor = get_cursor_pos()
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

    def _reflect_async(self, client: OpenAIVisionClient, category: str, episode_summary: str) -> None:
        """Run cheap text-only AI self-reflection in a daemon thread and store the resulting lesson."""
        def worker() -> None:
            lesson = client.reflect_on_episode(category, episode_summary)
            if lesson:
                self.memory.add_lesson(category, lesson, source="ai_reflection")
                self._emit_log("INFO", f"[LEARN] Self-reflection saved ({category}): {lesson}")

        threading.Thread(target=worker, name="COC-Reflect", daemon=True).start()

    def _run_stuck_recovery(
        self,
        win_info,
        stuck_act: BotAction,
        auto_cfg: Dict[str, Any],
        rec_cfg: Dict[str, Any],
    ) -> None:
        """Break out of repeated ineffective clicks via ESC, zoom-out, and an AI history warning."""
        dry_run = bool(auto_cfg.get("dry_run", True))
        focus = bool(auto_cfg.get("focus_before_click", True))
        steps_done: List[str] = []

        if not dry_run:
            if rec_cfg.get("auto_esc_on_stuck", True):
                press_key(win_info, "esc", focus=focus)
                steps_done.append("pressed ESC")
                self._sleep_interruptible(0.35)
            if rec_cfg.get("auto_zoom_on_stuck", True):
                zoom_out_village(win_info, notches=8, focus=focus)
                steps_done.append("zoomed out")
                self._sleep_interruptible(0.35)
        else:
            steps_done.append("dry-run recovery hint")

        summary = ", ".join(steps_done) if steps_done else "history hint"
        self.stats.last_action_text = f"Recovery #{self.stats.recoveries}: {summary}"
        self._emit_log("ACTION", f"Recovery #{self.stats.recoveries} completed ({summary}).")
        self._notify_discord(
            "notify_errors",
            f"Stuck-Loop Recovery #{self.stats.recoveries}",
            f"Repeated `{stuck_act.type}` had no effect (`{stuck_act.reason}`). Ran: **{summary}**.",
            color=COLOR_WARNING,
            frame_bgr=self._last_frame,
        )
        self.stats.recent_history.append(
            f"[STUCK RECOVERY] Previous '{stuck_act.type}' at ({stuck_act.x_norm}, {stuck_act.y_norm}) "
            f"had no effect ({stuck_act.reason}). Do NOT repeat that spot — try a different target, dismiss overlay, or wait."
        )
        if len(self.stats.recent_history) > 20:
            self.stats.recent_history = self.stats.recent_history[-20:]

    def _compute_next_break_time(self, sched_cfg: Dict[str, Any]) -> float:
        if not sched_cfg.get("breaks_enabled", False):
            return 0.0
        base_sec = max(60, int(sched_cfg.get("work_minutes", 45)) * 60)
        jitter_pct = max(0, min(50, int(sched_cfg.get("break_jitter_pct", 15)))) / 100.0
        factor = random.uniform(1.0 - jitter_pct, 1.0 + jitter_pct)
        return time.time() + base_sec * factor

    def _run_scheduled_break(self, sched_cfg: Dict[str, Any]) -> None:
        base_sec = max(30, int(sched_cfg.get("break_minutes", 10)) * 60)
        jitter_pct = max(0, min(50, int(sched_cfg.get("break_jitter_pct", 15)))) / 100.0
        dur = max(30, int(round(base_sec * random.uniform(1.0 - jitter_pct, 1.0 + jitter_pct))))
        self.stats.on_break = True
        self._emit_log("INFO", f"Scheduled break started ({dur // 60}m {dur % 60}s) — AI calls paused.")
        self._notify_discord(
            "notify_breaks",
            "Scheduled Break Started",
            f"Pausing AI calls for **{dur // 60}m {dur % 60}s**.",
            color=COLOR_INFO,
        )
        end_at = time.time() + dur
        while time.time() < end_at and not self._stop_event.is_set():
            rem = max(0, int(end_at - time.time()))
            self.stats.break_remaining_sec = rem
            mins, secs = divmod(rem, 60)
            self.stats.screen_state = f"On Break ({mins:02d}:{secs:02d} left)"
            self.stats.last_observation = f"Scheduled break active — resuming in {mins:02d}:{secs:02d}"
            self._emit_stats()
            self._sleep_interruptible(1.0)
        self.stats.on_break = False
        self.stats.break_remaining_sec = 0
        if not self._stop_event.is_set():
            self._emit_log("INFO", "Scheduled break finished — resuming bot.")
            self._notify_discord(
                "notify_breaks",
                "Break Finished — Resuming",
                "Bot is back online and resuming AI vision cycles.",
                color=COLOR_SUCCESS,
            )

    def _check_and_wait_for_user_mouse(self, auto_cfg: Dict[str, Any]) -> bool:
        """Yield control if the user moved the mouse away from the bot's last position."""
        if self._last_bot_cursor is None:
            return False
        cur = get_cursor_pos()
        moved = math.hypot(cur[0] - self._last_bot_cursor[0], cur[1] - self._last_bot_cursor[1])
        if moved < 60:
            return False

        idle_needed = max(2, int(auto_cfg.get("user_idle_resume_sec", 8)))
        self.stats.user_mouse_paused = True
        self.stats.screen_state = "Paused (User Mouse)"
        self._emit_log("INFO", f"User mouse moved ({int(moved)}px) — waiting {idle_needed}s of stillness to resume...")
        last_pos = cur
        still_since = time.time()

        while not self._stop_event.is_set():
            if auto_cfg.get("corner_failsafe", True) and check_corner_failsafe():
                self._emit_log("WARN", "Failsafe triggered while yielding to user mouse. Stopping bot.")
                self._stop_event.set()
                break
            now_pos = get_cursor_pos()
            if math.hypot(now_pos[0] - last_pos[0], now_pos[1] - last_pos[1]) > 8:
                last_pos = now_pos
                still_since = time.time()
            waited = time.time() - still_since
            rem = max(0, int(math.ceil(idle_needed - waited)))
            self.stats.last_observation = f"User mouse active — resuming in {rem}s of stillness"
            self._emit_stats()
            if waited >= idle_needed:
                break
            self._sleep_interruptible(0.25)

        self.stats.user_mouse_paused = False
        self._last_bot_cursor = get_cursor_pos()
        if not self._stop_event.is_set():
            self._emit_log("INFO", "Mouse idle — resuming bot.")
        return True

    def _sleep_interruptible(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end and not self._stop_event.is_set():
            time.sleep(min(0.12, max(0.02, end - time.time())))
