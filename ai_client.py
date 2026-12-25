"""OpenAI-compatible Vision API client with coordinate grid overlay and multi-action batching."""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from openai import OpenAI


@dataclass
class BotAction:
    type: str = "wait"  # click | hold | deploy_line | drag | scroll | key | wait | none
    x_norm: Optional[float] = None
    y_norm: Optional[float] = None
    x2_norm: Optional[float] = None
    y2_norm: Optional[float] = None
    count: int = 1
    duration_sec: float = 0.6
    delta: int = -120
    repeats: int = 1
    wait_after_ms: int = 0
    key: str = ""
    category: str = "general"
    reason: str = ""


@dataclass
class AIDecision:
    screen: str = "unknown"
    village_name: str = ""
    gold: Optional[int] = None
    elixir: Optional[int] = None
    dark_elixir: Optional[int] = None
    builders_free: Optional[int] = None
    enemy_gold: Optional[int] = None
    enemy_elixir: Optional[int] = None
    enemy_dark_elixir: Optional[int] = None
    enemy_th: Optional[int] = None
    battle_percent: Optional[int] = None
    battle_stars: Optional[int] = None
    observation: str = ""
    actions: List[BotAction] = field(default_factory=lambda: [BotAction()])
    raw_text: str = ""
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_used: int = 0

    @property
    def action(self) -> BotAction:
        """Backward-compatible accessor for the primary (first) action."""
        return self.actions[0] if self.actions else BotAction()


def draw_coordinate_grid(frame_bgr: np.ndarray, divisions: int = 10) -> np.ndarray:
    """Overlay a semi-transparent normalized (0.0-1.0) coordinate grid with edge labels.

    Dramatically improves click/deploy coordinate accuracy for Vision LLMs.
    """
    divs = max(4, min(20, int(divisions)))
    h, w = frame_bgr.shape[:2]
    overlay = frame_bgr.copy()

    line_color = (255, 220, 90)  # bright cyan-yellow (BGR)
    mid_color = (180, 160, 70)

    # Minor half-step lines (very faint)
    for i in range(1, divs * 2):
        if i % 2 == 0:
            continue
        frac = i / float(divs * 2)
        x = int(round(frac * (w - 1)))
        y = int(round(frac * (h - 1)))
        cv2.line(overlay, (x, 0), (x, h - 1), mid_color, 1, cv2.LINE_AA)
        cv2.line(overlay, (0, y), (w - 1, y), mid_color, 1, cv2.LINE_AA)

    out = cv2.addWeighted(overlay, 0.16, frame_bgr, 0.84, 0)

    # Major grid lines (0.1 .. 0.9)
    major_overlay = out.copy()
    for i in range(1, divs):
        frac = i / float(divs)
        x = int(round(frac * (w - 1)))
        y = int(round(frac * (h - 1)))
        cv2.line(major_overlay, (x, 0), (x, h - 1), line_color, 1, cv2.LINE_AA)
        cv2.line(major_overlay, (0, y), (w - 1, y), line_color, 1, cv2.LINE_AA)

    out = cv2.addWeighted(major_overlay, 0.42, out, 0.58, 0)

    # Crisp pill labels along all four borders
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.55, w / 2600.0))
    thickness = 1

    def _draw_pill(text: str, cx: int, cy: int) -> None:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        pad_x, pad_y = 4, 3
        x1 = max(0, min(w - tw - pad_x * 2 - 1, cx - tw // 2 - pad_x))
        y1 = max(0, min(h - th - pad_y * 2 - 1, cy - th // 2 - pad_y))
        x2 = x1 + tw + pad_x * 2
        y2 = y1 + th + pad_y * 2
        cv2.rectangle(out, (x1, y1), (x2, y2), (16, 18, 32), -1)
        cv2.rectangle(out, (x1, y1), (x2, y2), (90, 210, 255), 1)
        cv2.putText(out, text, (x1 + pad_x, y2 - pad_y), font, scale, (110, 240, 255), thickness, cv2.LINE_AA)

    for i in range(1, divs):
        frac = i / float(divs)
        label = f"{frac:.1f}" if divs == 10 else f"{frac:.2f}"
        x = int(round(frac * (w - 1)))
        y = int(round(frac * (h - 1)))
        _draw_pill(label, x, 12)
        _draw_pill(label, x, h - 13)
        _draw_pill(label, 18, y)
        _draw_pill(label, w - 19, y)

    return out


def encode_frame_base64(
    frame_bgr: np.ndarray,
    max_width: int = 1280,
    jpeg_quality: int = 80,
    coordinate_grid: bool = True,
    grid_divisions: int = 10,
) -> Tuple[str, int, int]:
    """Resize, optionally overlay coordinate grid, and JPEG-encode a BGR frame to base64."""
    h, w = frame_bgr.shape[:2]
    resized = frame_bgr
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        resized = cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    if coordinate_grid:
        resized = draw_coordinate_grid(resized, divisions=grid_divisions)

    ok, buf = cv2.imencode(
        ".jpg",
        resized,
        [int(cv2.IMWRITE_JPEG_QUALITY), max(40, min(95, int(jpeg_quality)))],
    )
    if not ok:
        raise RuntimeError("Failed to JPEG-encode captured screenshot")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    rh, rw = resized.shape[:2]
    return b64, rw, rh


def build_system_prompt(cfg: Dict[str, Any], memory_context: str = "") -> str:
    """Build a strict JSON system prompt reflecting enabled switches, grid, batching, and memory."""
    auto = cfg.get("automation", {})
    ai_cfg = cfg.get("ai", {})
    village_name = cfg.get("village_name", "").strip()
    custom = ai_cfg.get("custom_instructions", "").strip()
    use_grid = bool(ai_cfg.get("coordinate_grid", True))
    max_batch = max(1, min(20, int(ai_cfg.get("max_batch_actions", 8))))

    allowed: List[str] = []
    forbidden: List[str] = []

    rules = [
        ("collect_resources", "Collect gold mines, elixir collectors, dark elixir drills, and loot cart"),
        ("dismiss_popups", "Dismiss harmless popups, reconnect/reload prompts, or news dialogs"),
        ("claim_rewards", "Claim free event/season/pass rewards (never spend gems)"),
        ("auto_attack", "Start farming attacks, search for lootable bases, and deploy troops/spells/heroes"),
        ("auto_upgrade", "Upgrade buildings or walls using gold/elixir (never spend gems)"),
        ("builder_base", "Switch to Builder Base and collect/battle there"),
        ("clan_donations", "Open clan chat and donate/request troops"),
    ]
    for key, desc in rules:
        if auto.get(key, False):
            allowed.append(f"- {key}: {desc}")
        else:
            forbidden.append(f"- {key}: DO NOT perform ({desc})")

    allowed_block = "\n".join(allowed) if allowed else "- Observe only (return a single 'wait' action)"
    forbidden_block = "\n".join(forbidden) if forbidden else "- None"

    dry_note = (
        "NOTE: Dry-Run (Observe-Only) is currently ON, so still report the exact action(s) you WOULD execute."
        if auto.get("dry_run", True)
        else "Live control is ON — only propose accurate, safe actions."
    )

    grid_note = (
        "A normalized 0.0-1.0 coordinate grid is drawn directly over the screenshot (X left->right, Y top->bottom). "
        "Use the labeled grid lines to read exact x_norm and y_norm coordinates."
        if use_grid
        else "All coordinates must be normalized floats between 0.0 and 1.0 (0,0 = top-left, 1,1 = bottom-right)."
    )

    atk = cfg.get("attack", {})
    attack_block = ""
    if auto.get("auto_attack", False):
        mode = atk.get("loot_match_mode", "either")
        mode_desc = {
            "all": "ALL non-zero thresholds must be met",
            "either": "ANY non-zero threshold met (or Gold + Elixir >= sum of min_gold + min_elixir)",
            "combined": "Enemy Gold + Elixir >= min_gold + min_elixir",
        }.get(mode, "ANY non-zero threshold met")
        attack_block = f"""
ATTACK & LOOT RULES (auto_attack is ON):
- Strategy: {atk.get('strategy', '50% Loot Maxxing')}
- Minimum enemy loot: Gold >= {int(atk.get('min_gold', 300000)):,}, Elixir >= {int(atk.get('min_elixir', 300000)):,}, Dark Elixir >= {int(atk.get('min_dark_elixir', 2000)):,}
- Match rule: {mode_desc}
- Prefer dead bases (full outer collectors, unlit defenses): {'YES' if atk.get('prefer_dead_bases', True) else 'NO'}
- On 'attack_search' screen: read enemy available loot into enemy_loot. If it does NOT meet the threshold, click 'Next' with reason 'Next base: loot below threshold'. If it DOES meet the threshold, attack using batched deploy_line/hold/click actions.
- End battle early: {'YES — click End Battle -> Okay once damage >= ' + str(int(atk.get('end_battle_min_percent', 50))) + '% (1 star) or loot stops increasing' if atk.get('end_battle_early', True) else 'NO — let battle run to completion'}
- Hero abilities: {'Activate hero abilities during battle when helpful' if atk.get('use_hero_abilities', True) else 'Do not manually trigger hero abilities'}
"""

    return f"""You are an expert Clash of Clans vision automation agent running on Google Play Games on PC.
Analyze the provided game screenshot and return an ordered batch of 1 to {max_batch} actions to execute now.

Expected village name (if visible): {village_name or '(any)'}
{dry_note}
{grid_note}

ALLOWED behaviors:
{allowed_block}

DISALLOWED behaviors (strictly forbidden):
{forbidden_block}
{attack_block}
SUPPORTED ACTION TYPES:
- "click": left click at (x_norm, y_norm). Optional "count" (1-20) for rapid taps on the same spot.
- "hold": press and hold at (x_norm, y_norm) for "duration_sec" (0.2-3.0) to spam-deploy troops at one point.
- "deploy_line": rapidly tap "count" (2-25) evenly spaced points from (x_norm, y_norm) to (x2_norm, y2_norm) to spread troops along an edge.
- "drag": pan camera or swipe from (x_norm, y_norm) to (x2_norm, y2_norm) over "duration_sec".
- "scroll": mouse wheel at (x_norm, y_norm) with "delta" (-120 = zoom out, +120 = zoom in) and "repeats" (1-15). Use negative delta to zoom out if the village is zoomed in too close.
- "key": press a keyboard key ("esc", "enter", "space", etc.).
- "wait": pause without input ("duration_sec").

BATCHING GUIDELINES:
- You may return up to {max_batch} sequential actions in "actions" when targets are already visible on screen (e.g., click multiple full resource collectors in one batch, or in battle: scroll zoom out -> click troop slot -> deploy_line -> click hero slot -> click deploy).
- Stop the batch whenever the next step requires seeing a new screen (e.g., after clicking "Find a Match" or opening a menu).
- If no allowed action is needed right now, return one action with "type": "wait".

HARD SAFETY RULES:
- NEVER spend gems, buy store offers, leave clan, or change account settings.

Extra user instructions:
{custom or 'None'}
{memory_context}
Respond ONLY with a single valid JSON object (no markdown fences, no commentary) matching this schema:
{{
  "screen": "home_village | builder_base | attack_search | battle | shop | clan | loading | popup | unknown",
  "village_name": "string or empty",
  "resources": {{
    "gold": integer_or_null,
    "elixir": integer_or_null,
    "dark_elixir": integer_or_null,
    "builders_free": integer_or_null
  }},
  "enemy_loot": {{
    "gold": integer_or_null,
    "elixir": integer_or_null,
    "dark_elixir": integer_or_null,
    "town_hall": integer_1_to_17_or_null
  }},
  "battle": {{
    "percent": integer_0_to_100_or_null,
    "stars": integer_0_to_3_or_null
  }},
  "observation": "concise 1-sentence description of what is on screen",
  "actions": [
    {{
      "type": "click | hold | deploy_line | drag | scroll | key | wait",
      "x_norm": float_0_to_1_or_null,
      "y_norm": float_0_to_1_or_null,
      "x2_norm": float_0_to_1_or_null,
      "y2_norm": float_0_to_1_or_null,
      "count": 1,
      "duration_sec": 0.6,
      "delta": -120,
      "repeats": 1,
      "wait_after_ms": 150,
      "key": "",
      "category": "collect_resources | dismiss_popups | claim_rewards | auto_attack | auto_upgrade | builder_base | clan_donations | wait",
      "reason": "short explanation for this step"
    }}
  ]
}}"""


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Parse JSON even if a model wraps it in markdown fences or extra prose."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Model did not return valid JSON: {text[:240]}")


def _to_int_or_none(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str):
        digits = re.sub(r"[^\d]", "", val)
        return int(digits) if digits else None
    return None


def _to_signed_int(val: Any, default: int) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(round(float(val)))
    except Exception:
        return default


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return max(0.0, min(1.0, f))
    except Exception:
        return None


def _to_positive_float(val: Any, default: float, lo: float = 0.05, hi: float = 10.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return max(lo, min(hi, float(val)))
    except Exception:
        return default


def _parse_action_dict(act: Dict[str, Any]) -> BotAction:
    return BotAction(
        type=str(act.get("type", "wait") or "wait").strip().lower(),
        x_norm=_to_float_or_none(act.get("x_norm")),
        y_norm=_to_float_or_none(act.get("y_norm")),
        x2_norm=_to_float_or_none(act.get("x2_norm")),
        y2_norm=_to_float_or_none(act.get("y2_norm")),
        count=max(1, min(25, _to_signed_int(act.get("count"), 1))),
        duration_sec=_to_positive_float(act.get("duration_sec"), 0.6, lo=0.1, hi=5.0),
        delta=_to_signed_int(act.get("delta"), -120),
        repeats=max(1, min(25, _to_signed_int(act.get("repeats"), 1))),
        wait_after_ms=max(0, min(5000, _to_signed_int(act.get("wait_after_ms"), 0))),
        key=str(act.get("key", "") or "").strip(),
        category=str(act.get("category", "general") or "general").strip().lower(),
        reason=str(act.get("reason", "") or "").strip(),
    )


def parse_decision_json(raw_text: str, max_batch: int = 8) -> AIDecision:
    """Parse raw model JSON output into a typed AIDecision (supports both actions[] and legacy action)."""
    data = _extract_json_object(raw_text)
    res = data.get("resources") if isinstance(data.get("resources"), dict) else {}
    enemy = data.get("enemy_loot") if isinstance(data.get("enemy_loot"), dict) else {}
    battle = data.get("battle") if isinstance(data.get("battle"), dict) else {}

    parsed_actions: List[BotAction] = []
    raw_actions = data.get("actions")
    if isinstance(raw_actions, list) and raw_actions:
        for item in raw_actions[: max(1, int(max_batch))]:
            if isinstance(item, dict):
                parsed_actions.append(_parse_action_dict(item))
    elif isinstance(data.get("action"), dict):
        parsed_actions.append(_parse_action_dict(data["action"]))

    if not parsed_actions:
        parsed_actions.append(BotAction(type="wait", category="wait", reason="No action returned"))

    return AIDecision(
        screen=str(data.get("screen", "unknown") or "unknown").strip(),
        village_name=str(data.get("village_name", "") or "").strip(),
        gold=_to_int_or_none(res.get("gold")),
        elixir=_to_int_or_none(res.get("elixir")),
        dark_elixir=_to_int_or_none(res.get("dark_elixir")),
        builders_free=_to_int_or_none(res.get("builders_free")),
        enemy_gold=_to_int_or_none(enemy.get("gold")),
        enemy_elixir=_to_int_or_none(enemy.get("elixir")),
        enemy_dark_elixir=_to_int_or_none(enemy.get("dark_elixir")),
        enemy_th=_to_int_or_none(enemy.get("town_hall") if enemy.get("town_hall") is not None else data.get("enemy_th")),
        battle_percent=_to_int_or_none(battle.get("percent")),
        battle_stars=_to_int_or_none(battle.get("stars")),
        observation=str(data.get("observation", "") or "").strip(),
        actions=parsed_actions,
        raw_text=raw_text,
    )


class OpenAIVisionClient:
    """Thin wrapper around the OpenAI Python SDK for any OpenAI-compatible endpoint."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0):
        self.base_url = (base_url or "https://api.openai.com/v1").strip()
        effective_key = (api_key or "").strip() or "local-no-key"
        self.model = (model or "gpt-4o-mini").strip()
        self.timeout = float(timeout)
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=effective_key,
            timeout=self.timeout,
        )

    def test_connection(self) -> Tuple[bool, str]:
        """Verify endpoint reachability and model availability with a tiny text ping."""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Reply with OK"}],
                max_tokens=8,
                temperature=0.0,
            )
            reply = (resp.choices[0].message.content or "").strip()
            return True, f"Connected to {self.model} (reply: '{reply[:40]}')"
        except Exception as exc:
            return False, f"Connection failed: {exc}"

    def analyze_screen(
        self,
        frame_bgr: np.ndarray,
        cfg: Dict[str, Any],
        recent_history: Optional[List[str]] = None,
        memory_context: str = "",
    ) -> AIDecision:
        ai_cfg = cfg.get("ai", {})
        use_grid = bool(ai_cfg.get("coordinate_grid", True))
        grid_divs = int(ai_cfg.get("grid_divisions", 10))
        max_batch = max(1, min(20, int(ai_cfg.get("max_batch_actions", 8))))

        b64, rw, rh = encode_frame_base64(
            frame_bgr,
            max_width=int(ai_cfg.get("image_max_width", 1280)),
            jpeg_quality=int(ai_cfg.get("jpeg_quality", 80)),
            coordinate_grid=use_grid,
            grid_divisions=grid_divs,
        )

        system_prompt = build_system_prompt(cfg, memory_context=memory_context)
        history_block = ""
        if recent_history:
            history_block = "\nRecent bot actions:\n" + "\n".join(f"- {h}" for h in recent_history[-6:])

        user_text = (
            f"Current Clash of Clans screenshot ({rw}x{rh}). "
            f"Identify screen state, resources, and up to {max_batch} ordered actions as JSON.{history_block}"
        )

        # Give larger token budget when batching multiple actions
        req_max_tokens = max(int(ai_cfg.get("max_tokens", 512)), 256 + max_batch * 90)

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=float(ai_cfg.get("temperature", 0.2)),
            max_tokens=req_max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        raw_text = (resp.choices[0].message.content or "").strip()
        prompt_tok = 0
        comp_tok = 0
        tokens = 0
        usage = getattr(resp, "usage", None)
        if usage is not None:
            prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tok + comp_tok))

        decision = parse_decision_json(raw_text, max_batch=max_batch)
        decision.latency_ms = latency_ms
        decision.prompt_tokens = prompt_tok
        decision.completion_tokens = comp_tok
        decision.tokens_used = tokens
        return decision

    def reflect_on_episode(self, category: str, episode_summary: str) -> Optional[str]:
        """Cheap text-only self-reflection call (no image) to distill 1 reusable lesson."""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                max_tokens=90,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a Clash of Clans bot coach performing self-reflection. "
                            "Given an attack or village management outcome, write ONE concise, concrete, "
                            "actionable lesson (max 25 words) to improve future performance. "
                            "Output ONLY the single sentence, no bullet points or quotes."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Category: {category}\nEpisode:\n{episode_summary}",
                    },
                ],
            )
            lesson = (resp.choices[0].message.content or "").strip().strip('"').strip("'")
            return lesson if len(lesson) >= 8 else None
        except Exception:
            return None
