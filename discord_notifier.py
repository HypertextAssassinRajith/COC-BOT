"""Discord Webhook event notifications and Bot REST remote-control client.

Uses Python's standard library (urllib) so no extra dependencies or asyncio loops
are required alongside PySide6. Supports:
  - Sending rich embeds + optional PNG screenshot attachments via Webhook URL OR Bot Token + Channel ID
  - Polling a Discord channel via Bot Token for remote control commands (!status, !screen, !start,
    !pause, !stop, !dryrun, !zoom, !logs, !help) with optional Allowed User ID restrictions
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

DISCORD_API_BASE = "https://discord.com/api/v10"
USER_AGENT = "COC-AI-Bot/2.4 (https://github.com/HypertextAssassinRajith/COC-BOT)"

# Rekt Night accent colors (decimal RGB for Discord embeds)
COLOR_PRIMARY = 0xFF3B5C
COLOR_SUCCESS = 0x22D39A
COLOR_WARNING = 0xFFB938
COLOR_INFO = 0x4CC2FF
COLOR_DANGER = 0xFF3B5C


def _encode_png(frame_bgr: Optional[np.ndarray], max_width: int = 1024) -> Optional[bytes]:
    if frame_bgr is None:
        return None
    try:
        h, w = frame_bgr.shape[:2]
        img = frame_bgr
        if max_width > 0 and w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(
                frame_bgr,
                (max_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".png", img)
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _build_multipart(payload: Dict[str, Any], png_bytes: bytes, filename: str = "screen.png") -> Tuple[bytes, str]:
    boundary = f"----COCBotBoundary{uuid.uuid4().hex}"
    parts: List[bytes] = []

    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="payload_json"\r\n'
            f"Content-Type: application/json\r\n\r\n"
            f"{json.dumps(payload)}\r\n"
        ).encode("utf-8")
    )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files[0]"; filename="{filename}"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(png_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    body = b"".join(parts)
    content_type = f"multipart/form-data; boundary={boundary}"
    return body, content_type


def _http_request(
    method: str,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: float = 15.0,
) -> Tuple[int, str]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            text = resp.read().decode("utf-8", errors="replace")
            return status, text
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        raise RuntimeError(f"HTTP {exc.code}: {err_body[:240]}") from exc
    except Exception as exc:
        raise RuntimeError(str(exc)) from exc


class DiscordNotifier:
    """Sends Discord notifications via Webhook URL or Bot Token + Channel ID."""

    def __init__(self, discord_cfg: Optional[Dict[str, Any]] = None):
        self._lock = threading.Lock()
        self._cfg: Dict[str, Any] = dict(discord_cfg or {})

    def update_config(self, discord_cfg: Dict[str, Any]) -> None:
        with self._lock:
            self._cfg = dict(discord_cfg or {})

    def _get_cfg(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._cfg)

    def _target(self, cfg: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, str]]:
        webhook = str(cfg.get("webhook_url", "") or "").strip()
        if webhook:
            return webhook, {}
        token = str(cfg.get("bot_token", "") or "").strip()
        channel_id = str(cfg.get("channel_id", "") or "").strip()
        if token and channel_id:
            return f"{DISCORD_API_BASE}/channels/{channel_id}/messages", {"Authorization": f"Bot {token}"}
        return None, {}

    def is_configured(self) -> bool:
        url, _ = self._target(self._get_cfg())
        return bool(url)

    def send_embed(
        self,
        title: str,
        description: str = "",
        color: int = COLOR_INFO,
        fields: Optional[List[Tuple[str, str, bool]]] = None,
        frame_bgr: Optional[np.ndarray] = None,
        force: bool = False,
        footer: str = "COC AI Bot · Google Play Games on PC",
    ) -> Tuple[bool, str]:
        cfg = self._get_cfg()
        if not force and not cfg.get("enabled", False):
            return False, "Discord notifications disabled"

        url, auth_headers = self._target(cfg)
        if not url:
            return False, "Set a Discord Webhook URL or Bot Token + Channel ID first."

        embed: Dict[str, Any] = {
            "title": title[:256],
            "color": int(color),
            "footer": {"text": footer},
        }
        if description:
            embed["description"] = description[:4000]
        if fields:
            embed["fields"] = [
                {"name": str(n)[:256], "value": str(v)[:1024] or "—", "inline": bool(inl)}
                for n, v, inl in fields[:25]
            ]

        png_bytes = None
        if frame_bgr is not None and (force or cfg.get("attach_screenshots", True)):
            png_bytes = _encode_png(frame_bgr)
            if png_bytes:
                embed["image"] = {"url": "attachment://screen.png"}

        payload: Dict[str, Any] = {"embeds": [embed]}

        try:
            if png_bytes:
                body, ctype = _build_multipart(payload, png_bytes, "screen.png")
                headers = {**auth_headers, "Content-Type": ctype}
            else:
                body = json.dumps(payload).encode("utf-8")
                headers = {**auth_headers, "Content-Type": "application/json"}
            _http_request("POST", url, headers=headers, body=body, timeout=15.0)
            return True, "Sent Discord message."
        except Exception as exc:
            return False, f"Discord send failed: {exc}"

    def send_embed_async(
        self,
        title: str,
        description: str = "",
        color: int = COLOR_INFO,
        fields: Optional[List[Tuple[str, str, bool]]] = None,
        frame_bgr: Optional[np.ndarray] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        frame_copy = frame_bgr.copy() if frame_bgr is not None else None

        def worker() -> None:
            ok, msg = self.send_embed(
                title=title,
                description=description,
                color=color,
                fields=fields,
                frame_bgr=frame_copy,
            )
            if not ok and on_error and "disabled" not in msg.lower():
                on_error(msg)

        threading.Thread(target=worker, name="Discord-Notify", daemon=True).start()

    def test_webhook(self) -> Tuple[bool, str]:
        return self.send_embed(
            title="COC AI Bot — Test Notification",
            description="Discord notifications are connected and ready!",
            color=COLOR_SUCCESS,
            fields=[
                ("Platform", "Google Play Games on PC", True),
                ("Status", "Connected", True),
            ],
            force=True,
        )

    def test_bot_connection(self) -> Tuple[bool, str]:
        cfg = self._get_cfg()
        token = str(cfg.get("bot_token", "") or "").strip()
        channel_id = str(cfg.get("channel_id", "") or "").strip()
        if not token:
            return False, "Bot Token is empty."
        if not channel_id:
            return False, "Channel ID is empty."
        headers = {"Authorization": f"Bot {token}"}
        try:
            _, me_raw = _http_request("GET", f"{DISCORD_API_BASE}/users/@me", headers=headers)
            me = json.loads(me_raw)
            bot_name = me.get("username", "unknown")
            _, ch_raw = _http_request("GET", f"{DISCORD_API_BASE}/channels/{channel_id}", headers=headers)
            ch = json.loads(ch_raw)
            ch_name = ch.get("name", channel_id)
            return True, f"Connected as @{bot_name} in #{ch_name}"
        except Exception as exc:
            return False, f"Bot connection failed: {exc}"


def parse_allowed_user_ids(raw: str) -> set[str]:
    """Parse comma/space separated Discord user IDs into a set of strings."""
    if not raw:
        return set()
    tokens = raw.replace(";", ",").replace(" ", ",").split(",")
    return {t.strip() for t in tokens if t.strip().isdigit()}


class DiscordRemoteController:
    """Polls a Discord channel via Bot Token for remote control commands."""

    def __init__(
        self,
        on_command: Callable[[str, str, str], None],
        on_log: Optional[Callable[[str, str], None]] = None,
    ):
        self.on_command = on_command  # (command_name, arg_str, author_tag)
        self.on_log = on_log
        self._lock = threading.Lock()
        self._cfg: Dict[str, Any] = {}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_msg_id: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _log(self, level: str, msg: str) -> None:
        if self.on_log:
            ts = time.strftime("%H:%M:%S")
            self.on_log(level, f"{ts} [{level}] {msg}")

    def start(self, discord_cfg: Dict[str, Any]) -> bool:
        with self._lock:
            self._cfg = dict(discord_cfg or {})

        if not self._cfg.get("remote_control_enabled", False):
            self.stop()
            return False

        token = str(self._cfg.get("bot_token", "") or "").strip()
        channel_id = str(self._cfg.get("channel_id", "") or "").strip()
        if not token or not channel_id:
            self._log("WARN", "Discord remote control enabled, but Bot Token or Channel ID is missing.")
            self.stop()
            return False

        if self.is_running:
            return True

        self._stop_event.clear()
        self._last_msg_id = None
        self._thread = threading.Thread(target=self._poll_loop, name="Discord-Remote", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()

    def reply_embed(
        self,
        title: str,
        description: str = "",
        color: int = COLOR_INFO,
        fields: Optional[List[Tuple[str, str, bool]]] = None,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> Tuple[bool, str]:
        with self._lock:
            cfg = dict(self._cfg)
        notifier = DiscordNotifier(
            {
                "enabled": True,
                "webhook_url": "",
                "bot_token": cfg.get("bot_token", ""),
                "channel_id": cfg.get("channel_id", ""),
                "attach_screenshots": True,
            }
        )
        return notifier.send_embed(
            title=title,
            description=description,
            color=color,
            fields=fields,
            frame_bgr=frame_bgr,
            force=True,
        )

    def _poll_loop(self) -> None:
        with self._lock:
            cfg = dict(self._cfg)
        token = str(cfg.get("bot_token", "") or "").strip()
        channel_id = str(cfg.get("channel_id", "") or "").strip()
        headers = {"Authorization": f"Bot {token}"}

        # Seed last_msg_id with the latest existing message so old commands aren't replayed
        try:
            _, raw = _http_request(
                "GET",
                f"{DISCORD_API_BASE}/channels/{channel_id}/messages?limit=1",
                headers=headers,
                timeout=12.0,
            )
            msgs = json.loads(raw)
            if isinstance(msgs, list) and msgs:
                self._last_msg_id = str(msgs[0].get("id", ""))
            self._log("INFO", f"Discord remote control listening in channel {channel_id}.")
        except Exception as exc:
            self._log("ERROR", f"Discord remote control init failed: {exc}")
            return

        while not self._stop_event.is_set():
            with self._lock:
                cfg = dict(self._cfg)
            if not cfg.get("remote_control_enabled", False):
                break

            poll_sec = max(2.0, float(cfg.get("poll_interval_sec", 4.0)))
            prefix = str(cfg.get("command_prefix", "!") or "!").strip() or "!"
            allowed_ids = parse_allowed_user_ids(str(cfg.get("allowed_user_ids", "") or ""))
            channel_id = str(cfg.get("channel_id", "") or "").strip()
            token = str(cfg.get("bot_token", "") or "").strip()
            headers = {"Authorization": f"Bot {token}"}

            url = f"{DISCORD_API_BASE}/channels/{channel_id}/messages?limit=10"
            if self._last_msg_id:
                url += f"&after={self._last_msg_id}"

            try:
                _, raw = _http_request("GET", url, headers=headers, timeout=12.0)
                msgs = json.loads(raw)
                if isinstance(msgs, list) and msgs:
                    # Discord returns newest first; process oldest -> newest
                    for m in reversed(msgs):
                        msg_id = str(m.get("id", ""))
                        if msg_id:
                            self._last_msg_id = msg_id
                        author = m.get("author") or {}
                        if author.get("bot"):
                            continue
                        author_id = str(author.get("id", ""))
                        author_name = str(author.get("username", "user"))
                        content = str(m.get("content", "") or "").strip()
                        if not content.startswith(prefix):
                            continue
                        if allowed_ids and author_id not in allowed_ids:
                            self._log("WARN", f"Ignored Discord command from unauthorized user @{author_name} ({author_id}).")
                            continue

                        body = content[len(prefix) :].strip()
                        if not body:
                            continue
                        parts = body.split(maxsplit=1)
                        cmd = parts[0].lower()
                        arg = parts[1].strip() if len(parts) > 1 else ""
                        self._log("INFO", f"Discord command from @{author_name}: {prefix}{cmd} {arg}".strip())
                        self.on_command(cmd, arg, author_name)
            except Exception as exc:
                self._log("WARN", f"Discord poll error: {exc}")

            end = time.time() + poll_sec
            while time.time() < end and not self._stop_event.is_set():
                time.sleep(0.25)

        self._log("INFO", "Discord remote control stopped.")
