"""Configuration persistence for COC AI Bot.

Non-secret defaults live in config.json; user overrides and the API key are saved
in config.local.json (gitignored) so secrets are never accidentally committed.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
LOCAL_CONFIG_FILE = os.path.join(BASE_DIR, "config.local.json")

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.5-flash",
    },
    "Google Gemini (OpenAI Compat)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
    },
    "Ollama (Local)": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5vl:7b",
    },
    "LM Studio (Local)": {
        "base_url": "http://localhost:1234/v1",
        "model": "local-model",
    },
    "Custom": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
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
