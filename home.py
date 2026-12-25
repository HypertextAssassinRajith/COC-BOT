"""COC AI Bot entrypoint for Google Play Games on PC.

Default mode launches the Clash Rekt Bot-style PySide6 dashboard.
Pass --headless to run the OpenAI-compatible AI vision loop (and optional Discord remote control)
directly in the terminal.
"""

from __future__ import annotations

import argparse
import time

from bot_engine import BotEngine
from capture import capture_window, find_game_window, zoom_out_village
from config_store import load_config, save_config
from discord_notifier import (
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_SUCCESS,
    COLOR_WARNING,
    DiscordRemoteController,
)


def run_headless() -> int:
    cfg = load_config()
    logs: list[str] = []

    def log_cb(_lvl: str, line: str) -> None:
        logs.append(line)
        if len(logs) > 500:
            del logs[:-500]
        print(line, flush=True)

    engine = BotEngine(on_log=log_cb)
    remote: DiscordRemoteController | None = None

    def handle_cmd(cmd: str, arg: str, author: str) -> None:
        nonlocal cfg
        if remote is None:
            return
        prefix = cfg.get("discord", {}).get("command_prefix", "!") or "!"
        if cmd in ("help", "commands"):
            remote.reply_embed(
                "COC AI Bot (Headless) — Commands",
                f"`{prefix}status`, `{prefix}screen`, `{prefix}memory`, `{prefix}start`, `{prefix}pause`, "
                f"`{prefix}stop`, `{prefix}dryrun on|off`, `{prefix}zoom`, `{prefix}logs`",
            )
        elif cmd in ("memory", "learn", "lessons"):
            remote.reply_embed("Self-Learning Memory", f"```\n{engine.memory.summary_text()[:3800]}\n```")
        elif cmd == "status":
            state = "Paused" if engine.is_paused else ("Running" if engine.is_running else "Idle")
            remote.reply_embed(f"Bot Status: {state}", engine.stats.last_observation, fields=engine._summary_fields())
        elif cmd in ("screen", "screenshot", "ss"):
            frame, info, status = capture_window(cfg.get("window_title", "Clash of Clans"))
            if frame is not None and info is not None:
                remote.reply_embed(f"Live Screenshot — {info.title}", status, frame_bgr=frame)
            else:
                remote.reply_embed("Screenshot Failed", status, color=COLOR_DANGER)
        elif cmd == "start":
            if not engine.is_running:
                engine.start(cfg)
            remote.reply_embed("Start", f"Requested by @{author}.", color=COLOR_SUCCESS)
        elif cmd in ("pause", "resume"):
            paused = engine.pause_toggle()
            remote.reply_embed("Paused" if paused else "Resumed", f"Requested by @{author}.", color=COLOR_WARNING)
        elif cmd == "stop":
            engine.stop()
            remote.reply_embed("Stop", f"Stopping bot (requested by @{author}).", color=COLOR_DANGER)
        elif cmd == "dryrun" and arg.lower() in ("on", "off"):
            val = arg.lower() == "on"
            cfg.setdefault("automation", {})["dry_run"] = val
            save_config(cfg)
            engine.update_config(cfg)
            remote.reply_embed(f"Dry-Run {'ON' if val else 'OFF'}", f"Updated by @{author}.", color=COLOR_INFO)
        elif cmd == "zoom":
            info = find_game_window(cfg.get("window_title", "Clash of Clans"))
            if info:
                zoom_out_village(info, notches=int(cfg.get("automation", {}).get("zoom_notches", 12)))
                remote.reply_embed("Zoomed Out", info.title, color=COLOR_SUCCESS)
        elif cmd == "logs":
            tail = "\n".join(logs[-15:]) or "(no logs)"
            remote.reply_embed("Recent Logs", f"```\n{tail[-3800:]}\n```")

    remote = DiscordRemoteController(on_command=handle_cmd, on_log=log_cb)
    remote.start(cfg.get("discord", {}))
    engine.start(cfg)
    try:
        while engine.is_running or remote.is_running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        remote.stop()
        engine.stop()
        time.sleep(0.5)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="COC AI Bot for Google Play Games on PC")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run the AI vision bot in the terminal without the desktop dashboard.",
    )
    args = parser.parse_args()

    if args.headless:
        return run_headless()

    from dashboard import launch_dashboard

    return launch_dashboard()


if __name__ == "__main__":
    raise SystemExit(main())
