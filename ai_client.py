"""OpenAI-compatible Vision API client for Clash of Clans automation."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from openai import OpenAI


@dataclass
class BotAction:
    type: str = "wait"  # click | drag | key | wait | none
    x_norm: Optional[float] = None
    y_norm: Optional[float] = None
    x2_norm: Optional[float] = None
    y2_norm: Optional[float] = None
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
    observation: str = ""
    action: BotAction = field(default_factory=BotAction)
    raw_text: str = ""
    latency_ms: int = 0
    tokens_used: int = 0


def encode_frame_base64(
    frame_bgr: np.ndarray,
    max_width: int = 1280,
    jpeg_quality: int = 80,
) -> Tuple[str, int, int]:
    """Resize and JPEG-encode a BGR frame to a base64 string."""
    h, w = frame_bgr.shape[:2]
    resized = frame_bgr
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        resized = cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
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


def build_system_prompt(cfg: Dict[str, Any]) -> str:
    """Build a strict JSON system prompt reflecting the user's enabled bot switches."""
    auto = cfg.get("automation", {})
    village_name = cfg.get("village_name", "").strip()
    custom = cfg.get("ai", {}).get("custom_instructions", "").strip()

    allowed: List[str] = []
    forbidden: List[str] = []

    rules = [
        ("collect_resources", "Collect gold mines, elixir collectors, dark elixir drills, and loot cart"),
        ("dismiss_popups", "Dismiss harmless popups, reconnect/reload prompts, or news dialogs"),
        ("claim_rewards", "Claim free event/season/pass rewards (never spend gems)"),
        ("auto_attack", "Start farming attacks, search for lootable bases, and deploy troops"),
        ("auto_upgrade", "Upgrade buildings or walls using gold/elixir (never spend gems)"),
        ("builder_base", "Switch to Builder Base and collect/battle there"),
        ("clan_donations", "Open clan chat and donate/request troops"),
    ]
    for key, desc in rules:
        if auto.get(key, False):
            allowed.append(f"- {key}: {desc}")
        else:
            forbidden.append(f"- {key}: DO NOT perform ({desc})")

    allowed_block = "\n".join(allowed) if allowed else "- Observe only (return action.type = 'wait')"
    forbidden_block = "\n".join(forbidden) if forbidden else "- None"

    dry_note = (
        "NOTE: Dry-Run (Observe-Only) is currently ON, so still report what action you WOULD take."
        if auto.get("dry_run", True)
        else "Live control is ON — only propose accurate, safe clicks."
    )

    return f"""You are an expert Clash of Clans vision automation agent running on Google Play Games on PC.
Analyze the provided game screenshot and decide ONE single next action.

Expected village name (if visible): {village_name or '(any)'}
{dry_note}

ALLOWED behaviors:
{allowed_block}

DISALLOWED behaviors (strictly forbidden):
{forbidden_block}

HARD SAFETY RULES:
- NEVER spend gems, buy store offers, leave clan, or delete/change account settings.
- All coordinates MUST be normalized floats between 0.0 and 1.0 relative to the screenshot:
  (0.0, 0.0) is top-left, (1.0, 1.0) is bottom-right.
- If no allowed action is needed right now, return action.type = "wait".

Extra user instructions:
{custom or 'None'}

Respond ONLY with a single valid JSON object (no markdown fences, no commentary) using this exact schema:
{{
  "screen": "home_village | builder_base | attack_search | battle | shop | clan | loading | popup | unknown",
  "village_name": "string or empty",
  "resources": {{
    "gold": integer_or_null,
    "elixir": integer_or_null,
    "dark_elixir": integer_or_null,
    "builders_free": integer_or_null
  }},
  "observation": "concise 1-sentence description of what is on screen",
  "action": {{
    "type": "click | drag | key | wait | none",
    "x_norm": float_0_to_1_or_null,
    "y_norm": float_0_to_1_or_null,
    "x2_norm": float_0_to_1_or_null,
    "y2_norm": float_0_to_1_or_null,
    "key": "optional key like esc/enter/space or empty string",
    "category": "collect_resources | dismiss_popups | claim_rewards | auto_attack | auto_upgrade | builder_base | clan_donations | wait",
    "reason": "short explanation for this action"
  }}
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


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return max(0.0, min(1.0, f))
    except Exception:
        return None


class OpenAIVisionClient:
    """Thin wrapper around the OpenAI Python SDK for any OpenAI-compatible endpoint."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0):
        self.base_url = (base_url or "https://api.openai.com/v1").strip()
        # Local servers like Ollama/LM Studio accept any non-empty dummy key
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
    ) -> AIDecision:
        import time

        ai_cfg = cfg.get("ai", {})
        b64, rw, rh = encode_frame_base64(
            frame_bgr,
            max_width=int(ai_cfg.get("image_max_width", 1280)),
            jpeg_quality=int(ai_cfg.get("jpeg_quality", 80)),
        )

        system_prompt = build_system_prompt(cfg)
        history_block = ""
        if recent_history:
            history_block = "\nRecent bot actions:\n" + "\n".join(f"- {h}" for h in recent_history[-5:])

        user_text = (
            f"Current Clash of Clans screenshot ({rw}x{rh}). "
            f"Identify screen state, resources, and the best single next action as JSON.{history_block}"
        )

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=float(ai_cfg.get("temperature", 0.2)),
            max_tokens=int(ai_cfg.get("max_tokens", 512)),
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
        tokens = 0
        if getattr(resp, "usage", None) and getattr(resp.usage, "total_tokens", None):
            tokens = int(resp.usage.total_tokens)

        data = _extract_json_object(raw_text)
        res = data.get("resources") if isinstance(data.get("resources"), dict) else {}
        act = data.get("action") if isinstance(data.get("action"), dict) else {}

        action = BotAction(
            type=str(act.get("type", "wait") or "wait").strip().lower(),
            x_norm=_to_float_or_none(act.get("x_norm")),
            y_norm=_to_float_or_none(act.get("y_norm")),
            x2_norm=_to_float_or_none(act.get("x2_norm")),
            y2_norm=_to_float_or_none(act.get("y2_norm")),
            key=str(act.get("key", "") or "").strip(),
            category=str(act.get("category", "general") or "general").strip().lower(),
            reason=str(act.get("reason", "") or "").strip(),
        )

        return AIDecision(
            screen=str(data.get("screen", "unknown") or "unknown").strip(),
            village_name=str(data.get("village_name", "") or "").strip(),
            gold=_to_int_or_none(res.get("gold")),
            elixir=_to_int_or_none(res.get("elixir")),
            dark_elixir=_to_int_or_none(res.get("dark_elixir")),
            builders_free=_to_int_or_none(res.get("builders_free")),
            observation=str(data.get("observation", "") or "").strip(),
            action=action,
            raw_text=raw_text,
            latency_ms=latency_ms,
            tokens_used=tokens,
        )
