# computer_control.py — Real OS control via gestures using pyautogui + subprocess

import pyautogui
import subprocess
import platform
import os
import time

# Safety: disable pyautogui fail-safe corner (we control it via gestures)
pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0.0   # no delay between actions

_OS = platform.system()   # "Windows", "Darwin", "Linux"


# ─── Mouse ────────────────────────────────────────────────────────────────────

def move_mouse(nx: float, ny: float):
    """Move system mouse to normalised screen position (0–1)."""
    sw, sh = pyautogui.size()
    pyautogui.moveTo(int(nx * sw), int(ny * sh), duration=0)


def left_click():
    pyautogui.click()


def right_click():
    pyautogui.rightClick()


def double_click():
    pyautogui.doubleClick()


def scroll_up(amount: int = 3):
    pyautogui.scroll(amount)


def scroll_down(amount: int = 3):
    pyautogui.scroll(-amount)


# ─── Keyboard shortcuts ───────────────────────────────────────────────────────

def volume_up():
    if _OS == "Windows":
        pyautogui.press("volumeup")
    else:
        pyautogui.hotkey("ctrl", "up")


def volume_down():
    if _OS == "Windows":
        pyautogui.press("volumedown")
    else:
        pyautogui.hotkey("ctrl", "down")


def volume_mute():
    if _OS == "Windows":
        pyautogui.press("volumemute")
    else:
        pyautogui.hotkey("ctrl", "m")


def media_play_pause():
    pyautogui.press("playpause")


def media_next():
    pyautogui.press("nexttrack")


def media_prev():
    pyautogui.press("prevtrack")


def screenshot():
    """Take a screenshot and save to Desktop."""
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    fname   = os.path.join(desktop, f"holo_snap_{int(time.time())}.png")
    img = pyautogui.screenshot()
    img.save(fname)
    return fname


def switch_window():
    """Alt+Tab to switch windows."""
    pyautogui.hotkey("alt", "tab")


def show_desktop():
    if _OS == "Windows":
        pyautogui.hotkey("win", "d")
    elif _OS == "Darwin":
        pyautogui.hotkey("f11")
    else:
        pyautogui.hotkey("super", "d")


def lock_screen():
    if _OS == "Windows":
        pyautogui.hotkey("win", "l")
    elif _OS == "Darwin":
        pyautogui.hotkey("ctrl", "cmd", "q")
    else:
        subprocess.Popen(["xdg-screensaver", "lock"])


def open_browser():
    if _OS == "Windows":
        os.startfile("https://www.google.com")
    elif _OS == "Darwin":
        subprocess.Popen(["open", "https://www.google.com"])
    else:
        subprocess.Popen(["xdg-open", "https://www.google.com"])


def open_file_manager():
    if _OS == "Windows":
        subprocess.Popen(["explorer"])
    elif _OS == "Darwin":
        subprocess.Popen(["open", os.path.expanduser("~")])
    else:
        subprocess.Popen(["xdg-open", os.path.expanduser("~")])


def open_task_manager():
    if _OS == "Windows":
        subprocess.Popen(["taskmgr"])
    elif _OS == "Darwin":
        subprocess.Popen(["open", "-a", "Activity Monitor"])
    else:
        subprocess.Popen(["gnome-system-monitor"])


def zoom_in():
    pyautogui.hotkey("ctrl", "+")


def zoom_out():
    pyautogui.hotkey("ctrl", "-")


def copy():
    pyautogui.hotkey("ctrl", "c")


def paste():
    pyautogui.hotkey("ctrl", "v")


def undo():
    pyautogui.hotkey("ctrl", "z")
