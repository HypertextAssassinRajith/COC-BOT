"""Google Play Games on PC window detection, screen capture, and Win32 input helpers."""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import psutil
import win32api
import win32con
import win32gui
import win32process
import win32ui
from PIL import ImageGrab

WINDOW_TITLE_DEFAULT = "Clash of Clans"

EXCLUDED_PROCESSES = {
    "brave.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "opera.exe",
    "windowsterminal.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "code.exe",
    "rscode.exe",
    "explorer.exe",
}

GPG_PROCESSES = {
    "crosvm.exe",
    "client.exe",
    "googleplaygames.exe",
    "service.exe",
}


def enable_dpi_awareness() -> None:
    """Ensure Win32 coordinates match physical screen pixels on scaled displays."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


enable_dpi_awareness()


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    process_name: str
    client_x: int
    client_y: int
    width: int
    height: int
    minimized: bool


def find_game_window(title_query: str = WINDOW_TITLE_DEFAULT) -> Optional[WindowInfo]:
    """Locate the visible Clash of Clans window running under Google Play Games on PC."""
    target = (title_query or WINDOW_TITLE_DEFAULT).strip().lower()
    matches: list[tuple[bool, bool, int, str, str]] = []

    def enum_callback(hwnd: int, _extra) -> None:
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd).strip()
        if not title or target not in title.lower():
            return
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = psutil.Process(pid).name().lower()
        except Exception:
            proc_name = ""
        if proc_name in EXCLUDED_PROCESSES:
            return
        is_exact = title.lower() == target
        is_gpg = proc_name in GPG_PROCESSES
        matches.append((is_gpg, is_exact, hwnd, title, proc_name))

    win32gui.EnumWindows(enum_callback, None)
    if not matches:
        return None

    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, hwnd, title, proc_name = matches[0]
    minimized = bool(win32gui.IsIconic(hwnd))
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    width = max(0, right - left)
    height = max(0, bottom - top)
    try:
        client_x, client_y = win32gui.ClientToScreen(hwnd, (0, 0))
    except Exception:
        client_x, client_y = 0, 0

    return WindowInfo(
        hwnd=hwnd,
        title=title,
        process_name=proc_name or "unknown",
        client_x=client_x,
        client_y=client_y,
        width=width,
        height=height,
        minimized=minimized,
    )


def _capture_print_window(hwnd: int, width: int, height: int) -> Optional[np.ndarray]:
    """Capture client area via PrintWindow (PW_CLIENTONLY | PW_RENDERFULLCONTENT)."""
    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bitmap = win32ui.CreateBitmap()
    try:
        bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
        save_dc.SelectObject(bitmap)
        result = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 3)
        if result != 1:
            return None
        bmp_bytes = bitmap.GetBitmapBits(True)
        img = np.frombuffer(bmp_bytes, dtype=np.uint8).reshape((height, width, 4))
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if int(bgr.max()) == 0:
            return None
        return bgr
    except Exception:
        return None
    finally:
        try:
            win32gui.DeleteObject(bitmap.GetHandle())
        except Exception:
            pass
        try:
            save_dc.DeleteDC()
        except Exception:
            pass
        try:
            mfc_dc.DeleteDC()
        except Exception:
            pass
        try:
            win32gui.ReleaseDC(hwnd, hwnd_dc)
        except Exception:
            pass


def capture_window(
    title_query: str = WINDOW_TITLE_DEFAULT,
) -> Tuple[Optional[np.ndarray], Optional[WindowInfo], str]:
    """Capture BGR image of the Google Play Games window.

    Returns (image_bgr, window_info, capture_method_or_error).
    """
    info = find_game_window(title_query)
    if not info:
        return None, None, f"Window '{title_query}' not found"
    if info.minimized:
        return None, info, "Game window is minimized"
    if info.width <= 0 or info.height <= 0:
        return None, info, "Game window has zero size"

    img = _capture_print_window(info.hwnd, info.width, info.height)
    if img is not None:
        return img, info, "PrintWindow"

    try:
        grab = ImageGrab.grab(
            bbox=(
                info.client_x,
                info.client_y,
                info.client_x + info.width,
                info.client_y + info.height,
            ),
            all_screens=True,
        )
        bgr = cv2.cvtColor(np.array(grab), cv2.COLOR_RGB2BGR)
        return bgr, info, "ImageGrab"
    except Exception as exc:
        return None, info, f"Capture failed: {exc}"


def check_corner_failsafe() -> bool:
    """Return True if the user moved the cursor to the top-left corner (0..5, 0..5)."""
    try:
        x, y = win32api.GetCursorPos()
        return x <= 5 and y <= 5
    except Exception:
        return False


def focus_window(hwnd: int) -> None:
    """Bring the game window to the foreground if needed."""
    try:
        if win32gui.GetForegroundWindow() != hwnd:
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
            time.sleep(0.12)
    except Exception:
        pass


def norm_to_screen(info: WindowInfo, x_norm: float, y_norm: float) -> Tuple[int, int]:
    """Convert normalized (0..1) client coordinates to physical desktop pixel coordinates."""
    xn = max(0.0, min(1.0, float(x_norm)))
    yn = max(0.0, min(1.0, float(y_norm)))
    sx = info.client_x + int(round(xn * max(1, info.width - 1)))
    sy = info.client_y + int(round(yn * max(1, info.height - 1)))
    return sx, sy


def click_norm(
    info: WindowInfo,
    x_norm: float,
    y_norm: float,
    focus: bool = True,
    delay: float = 0.06,
    count: int = 1,
) -> Tuple[int, int]:
    """Perform one or more rapid left clicks at normalized coordinates inside the game client area."""
    if focus:
        focus_window(info.hwnd)
    sx, sy = norm_to_screen(info, x_norm, y_norm)
    taps = max(1, min(20, int(count)))
    win32api.SetCursorPos((sx, sy))
    time.sleep(0.03)
    for i in range(taps):
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.03)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        if i + 1 < taps:
            time.sleep(max(0.04, delay))
    return sx, sy


def hold_norm(
    info: WindowInfo,
    x_norm: float,
    y_norm: float,
    duration: float = 0.8,
    focus: bool = True,
) -> Tuple[int, int]:
    """Press and hold the left mouse button at normalized coordinates (ideal for rapid troop spam)."""
    if focus:
        focus_window(info.hwnd)
    sx, sy = norm_to_screen(info, x_norm, y_norm)
    hold_sec = max(0.1, min(4.0, float(duration)))
    win32api.SetCursorPos((sx, sy))
    time.sleep(0.03)
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(hold_sec)
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    return sx, sy


def deploy_line_norm(
    info: WindowInfo,
    x1_norm: float,
    y1_norm: float,
    x2_norm: float,
    y2_norm: float,
    count: int = 6,
    delay: float = 0.06,
    focus: bool = True,
) -> list[Tuple[int, int]]:
    """Tap evenly spaced points along a line segment (ideal for spreading troops along an edge)."""
    if focus:
        focus_window(info.hwnd)
    taps = max(2, min(25, int(count)))
    sx1, sy1 = norm_to_screen(info, x1_norm, y1_norm)
    sx2, sy2 = norm_to_screen(info, x2_norm, y2_norm)
    points: list[Tuple[int, int]] = []

    for i in range(taps):
        t = i / float(taps - 1)
        cx = int(round(sx1 + (sx2 - sx1) * t))
        cy = int(round(sy1 + (sy2 - sy1) * t))
        win32api.SetCursorPos((cx, cy))
        time.sleep(0.02)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.025)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        points.append((cx, cy))
        if i + 1 < taps:
            time.sleep(max(0.03, delay))
    return points


def scroll_norm(
    info: WindowInfo,
    x_norm: float = 0.5,
    y_norm: float = 0.5,
    delta: int = -120,
    repeats: int = 1,
    delay: float = 0.05,
    focus: bool = True,
) -> Tuple[int, int]:
    """Send mouse wheel scroll notches inside the game window (negative delta = zoom out)."""
    if focus:
        focus_window(info.hwnd)
    sx, sy = norm_to_screen(info, x_norm, y_norm)
    win32api.SetCursorPos((sx, sy))
    time.sleep(0.03)
    steps = max(1, min(25, int(repeats)))
    wheel_delta = int(delta) if int(delta) != 0 else -120
    for i in range(steps):
        win32api.mouse_event(win32con.MOUSEEVENTF_WHEEL, 0, 0, wheel_delta, 0)
        if i + 1 < steps:
            time.sleep(max(0.03, delay))
    return sx, sy


def zoom_out_village(info: WindowInfo, notches: int = 12, focus: bool = True) -> Tuple[int, int]:
    """Zoom all the way out on Google Play Games on PC using mouse wheel notches."""
    return scroll_norm(info, 0.5, 0.5, delta=-120, repeats=max(1, int(notches)), delay=0.04, focus=focus)


def drag_norm(
    info: WindowInfo,
    x1_norm: float,
    y1_norm: float,
    x2_norm: float,
    y2_norm: float,
    duration: float = 0.45,
    focus: bool = True,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Perform a smooth drag between two normalized coordinates inside the game window."""
    if focus:
        focus_window(info.hwnd)
    sx1, sy1 = norm_to_screen(info, x1_norm, y1_norm)
    sx2, sy2 = norm_to_screen(info, x2_norm, y2_norm)

    win32api.SetCursorPos((sx1, sy1))
    time.sleep(0.05)
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)

    steps = max(8, int(duration * 30))
    step_sleep = duration / steps
    for i in range(1, steps + 1):
        t = i / steps
        cx = int(round(sx1 + (sx2 - sx1) * t))
        cy = int(round(sy1 + (sy2 - sy1) * t))
        win32api.SetCursorPos((cx, cy))
        time.sleep(step_sleep)

    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    return (sx1, sy1), (sx2, sy2)


_KEY_VK_MAP = {
    "esc": win32con.VK_ESCAPE,
    "escape": win32con.VK_ESCAPE,
    "enter": win32con.VK_RETURN,
    "return": win32con.VK_RETURN,
    "space": win32con.VK_SPACE,
    "tab": win32con.VK_TAB,
    "up": win32con.VK_UP,
    "down": win32con.VK_DOWN,
    "left": win32con.VK_LEFT,
    "right": win32con.VK_RIGHT,
}


def press_key(info: WindowInfo, key_name: str, focus: bool = True) -> bool:
    """Press and release a single key in the game window."""
    key_norm = (key_name or "").strip().lower()
    vk = _KEY_VK_MAP.get(key_norm)
    if vk is None and len(key_norm) == 1:
        vk = ord(key_norm.upper())
    if vk is None:
        return False
    if focus:
        focus_window(info.hwnd)
    win32api.keybd_event(vk, 0, 0, 0)
    time.sleep(0.05)
    win32api.keybd_event(vk, 0, win32con.KEYEVENTF_KEYUP, 0)
    return True
