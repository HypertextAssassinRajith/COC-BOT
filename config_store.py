"""Configuration persistence for COC AI Bot.

Non-secret defaults live in config.json; user overrides and the API key are saved
in config.local.json (gitignored) so secrets are never accidentally committed.
"""

from __future__ import annotations

import copy
import datetime
import json
import os
from typing import Any, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
LOCAL_CONFIG_FILE = os.path.join(BASE_DIR, "config.local.json")

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "input_cost_per_1m": 0.15,
        "output_cost_per_1m": 0.60,
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.5-flash",
        "input_cost_per_1m": 0.15,
        "output_cost_per_1m": 0.60,
    },
    "Google Gemini (OpenAI Compat)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
        "input_cost_per_1m": 0.15,
        "output_cost_per_1m": 0.60,
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "input_cost_per_1m": 0.11,
        "output_cost_per_1m": 0.34,
    },
    "Ollama (Local)": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5vl:7b",
        "input_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.0,
    },
    "LM Studio (Local)": {
        "base_url": "http://localhost:1234/v1",
        "model": "local-model",
        "input_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.0,
    },
    "Custom": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "input_cost_per_1m": 0.15,
        "output_cost_per_1m": 0.60,
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "village_name": "-DEAN-",
    "window_title": "Clash of Clans",
    "theme": "night",
    "ai": {
        "provider": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "api_key": "",
        "model": "gpt-4o-mini",
        "temperature": 0.2,
        "max_tokens": 512,
        "image_max_width": 1280,
        "jpeg_quality": 80,
        "cycle_interval_sec": 4.0,
        "timeout_sec": 30.0,
        "coordinate_grid": True,
        "grid_divisions": 10,
        "max_batch_actions": 8,
        "skip_unchanged_frames": True,
        "frame_diff_threshold": 1.5,
        "max_skipped_cycles": 5,
        "input_cost_per_1m": 0.15,
        "output_cost_per_1m": 0.60,
        "custom_instructions": (
            "Prioritize collecting full gold mines, elixir collectors, dark elixir drills, "
            "and loot carts first. Dismiss harmless popups or reload screens safely. "
            "In battles or repetitive collection, batch multiple actions in one response."
        ),
    },
    "attack": {
        "strategy": "50% Loot Maxxing",
        "min_gold": 300000,
        "min_elixir": 300000,
        "min_dark_elixir": 2000,
        "loot_match_mode": "either",
        "prefer_dead_bases": True,
        "end_battle_early": True,
        "end_battle_min_percent": 50,
        "use_hero_abilities": True,
        "max_next_skips": 25,
    },
    "recovery": {
        "stuck_detection": True,
        "stuck_max_repeats": 3,
        "auto_esc_on_stuck": True,
        "auto_zoom_on_stuck": True,
    },
    "schedule": {
        "breaks_enabled": False,
        "work_minutes": 45,
        "break_minutes": 10,
        "break_jitter_pct": 15,
        "active_hours_enabled": False,
        "active_start_hour": 8,
        "active_end_hour": 23,
        "stop_after_minutes": 0,
    },
    "discord": {
        "enabled": False,
        "webhook_url": "",
        "remote_control_enabled": False,
        "bot_token": "",
        "channel_id": "",
        "allowed_user_ids": "",
        "command_prefix": "!",
        "poll_interval_sec": 4.0,
        "attach_screenshots": True,
        "notify_start_stop": True,
        "notify_battles": True,
        "notify_errors": True,
        "notify_breaks": True,
        "summary_interval_min": 30,
    },
    "memory": {
        "enabled": True,
        "ai_reflection_enabled": True,
        "skip_weak_th": True,
        "skip_min_samples": 3,
        "skip_min_avg_stars": 1.0,
        "max_lessons_in_prompt": 10,
    },
    "automation": {
        "dry_run": True,
        "collect_resources": True,
        "dismiss_popups": True,
        "claim_rewards": False,
        "auto_attack": False,
        "auto_upgrade": False,
        "builder_base": False,
        "clan_donations": False,
        "auto_zoom_out": True,
        "zoom_notches": 12,
        "human_mouse": True,
        "click_jitter_px": 4,
        "pause_on_user_mouse": True,
        "user_idle_resume_sec": 8,
        "focus_before_click": True,
        "corner_failsafe": True,
        "action_delay_sec": 0.35,
        "max_actions_per_session": 0,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def load_config() -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    for path in (CONFIG_FILE, LOCAL_CONFIG_FILE):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    cfg = _deep_merge(cfg, data)
            except Exception:
                pass

    # Fallback to environment variables if api_key is blank
    if not cfg["ai"].get("api_key"):
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            cfg["ai"]["api_key"] = env_key

    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    """Save full config (including API key) to config.local.json and non-secret basics to config.json."""
    with open(LOCAL_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)

    public_cfg = {
        "village_name": cfg.get("village_name", "-DEAN-"),
        "window_title": cfg.get("window_title", "Clash of Clans"),
        "theme": cfg.get("theme", "night"),
    }
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(public_cfg, f, indent=4)


def strip_secrets(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of cfg with API keys and Discord tokens/webhooks cleared."""
    clean = copy.deepcopy(cfg)
    if isinstance(clean.get("ai"), dict):
        clean["ai"]["api_key"] = ""
    if isinstance(clean.get("discord"), dict):
        clean["discord"]["webhook_url"] = ""
        clean["discord"]["bot_token"] = ""
    return clean


def export_settings_file(
    path: str,
    cfg: dict[str, Any],
    include_secrets: bool = False,
    memory_bundle: Optional[dict[str, Any]] = None,
) -> None:
    """Export settings (and optionally secrets & self-learning memory) to a JSON file."""
    cfg_out = copy.deepcopy(cfg) if include_secrets else strip_secrets(cfg)
    payload: dict[str, Any] = {
        "format": "coc-ai-bot-settings",
        "version": 1,
        "exported_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "includes_secrets": bool(include_secrets),
        "config": cfg_out,
    }
    if memory_bundle is not None:
        payload["memory_bundle"] = memory_bundle
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def import_settings_file(
    path: str,
    current_cfg: dict[str, Any],
) -> Tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Load and validate an exported settings JSON file, merging safely with defaults.

    Preserves existing local secrets if the imported file has blank secret fields.
    Returns (merged_config, optional_memory_bundle).
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("Invalid settings file: root JSON value must be an object.")

    memory_bundle: Optional[dict[str, Any]] = None
    if raw.get("format") == "coc-ai-bot-settings" and isinstance(raw.get("config"), dict):
        imported_cfg = raw["config"]
        if isinstance(raw.get("memory_bundle"), dict):
            memory_bundle = raw["memory_bundle"]
    else:
        # Also allow importing raw config.local.json / config.json files directly
        imported_cfg = raw

    merged = _deep_merge(DEFAULT_CONFIG, imported_cfg)

    # Keep existing local secrets if the imported file had them stripped/blank
    cur_ai = current_cfg.get("ai", {}) if isinstance(current_cfg.get("ai"), dict) else {}
    if not merged["ai"].get("api_key") and cur_ai.get("api_key"):
        merged["ai"]["api_key"] = cur_ai["api_key"]

    cur_disc = current_cfg.get("discord", {}) if isinstance(current_cfg.get("discord"), dict) else {}
    if not merged["discord"].get("webhook_url") and cur_disc.get("webhook_url"):
        merged["discord"]["webhook_url"] = cur_disc["webhook_url"]
    if not merged["discord"].get("bot_token") and cur_disc.get("bot_token"):
        merged["discord"]["bot_token"] = cur_disc["bot_token"]

    return merged, memory_bundle
