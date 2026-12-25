"""COC AI Bot entrypoint for Google Play Games on PC.

Default mode launches the Clash Rekt Bot-style PySide6 dashboard.
Pass --headless to run the OpenAI-compatible AI vision loop directly in the terminal.
"""

from __future__ import annotations

import argparse
import sys
import time

from bot_engine import BotEngine
from config_store import load_config


def run_headless() -> int:
    cfg = load_config()
    engine = BotEngine(on_log=lambda _lvl, line: print(line, flush=True))
    engine.start(cfg)
    try:
        while engine.is_running:
            time.sleep(0.5)
    except KeyboardInterrupt:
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
