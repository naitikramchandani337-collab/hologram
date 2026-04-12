# utils.py — Shared math helpers, smoothing, FPS counter, and settings I/O

import time
import json
import os
import math
import numpy as np
import cv2

from config import SETTINGS_FILE


# ─── FPS Counter ──────────────────────────────────────────────────────────────

class FPSCounter:
    """Rolling-average FPS tracker."""

    def __init__(self, window: int = 30):
        self._times = []
        self._window = window

    def tick(self) -> float:
        """Call once per frame; returns current smoothed FPS."""
        now = time.time()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


# ─── Distance helpers ─────────────────────────────────────────────────────────

def euclidean(p1, p2) -> float:
    """Euclidean distance between two (x, y) points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def normalised_distance(p1, p2, frame_w: int, frame_h: int) -> float:
    """
    Distance between two pixel points, normalised by frame diagonal
    so it stays consistent across resolutions.
    """
    diag = math.hypot(frame_w, frame_h)
    return euclidean(p1, p2) / diag


def midpoint(p1, p2):
    """Return the midpoint between two (x, y) points."""
    return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)


# ─── Smoothing ────────────────────────────────────────────────────────────────

class EMAFilter:
    """
    Exponential Moving Average filter for smoothing noisy values.
    alpha close to 1 → fast response; close to 0 → heavy smoothing.
    """

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self._value = None

    def update(self, new_value):
        """Accept scalar, list, tuple, or numpy array. Returns smoothed value."""
        if self._value is None:
            self._value = np.array(new_value, dtype=float)
        else:
            self._value = self.alpha * np.array(new_value, dtype=float) \
                        + (1 - self.alpha) * self._value
        if isinstance(new_value, (int, float)):
            return float(self._value)
        return tuple(self._value.astype(int)) if isinstance(new_value, tuple) \
               else self._value.copy()

    def reset(self):
        self._value = None


class AccelCursor:
    """
    Acceleration + damping cursor model.

    Small movements → slow, precise cursor.
    Large movements → fast cursor with momentum.

    Works entirely in normalised (0–1) space; call to_px() for pixel output.
    """

    def __init__(self, accel_factor: float = 3.5,
                 accel_threshold: float = 0.04,
                 damping: float = 0.75,
                 smooth_alpha: float = 0.20):
        self._accel_factor    = accel_factor
        self._accel_threshold = accel_threshold
        self._damping         = damping
        self._smooth          = EMAFilter(smooth_alpha)

        self._pos_n  = np.array([0.5, 0.5])   # current normalised position
        self._vel_n  = np.array([0.0, 0.0])   # current velocity (normalised/frame)
        self._prev_n = np.array([0.5, 0.5])   # previous raw input

    def update(self, target_n: tuple) -> tuple:
        """
        Feed the raw normalised finger position.
        Returns smoothed normalised (x, y) cursor position.
        """
        t = np.array(target_n, dtype=float)

        # Raw delta from last input
        delta = t - self._prev_n
        self._prev_n = t.copy()

        speed = float(np.linalg.norm(delta))

        # Acceleration: amplify velocity when movement is large
        if speed > self._accel_threshold:
            accel = 1.0 + (speed - self._accel_threshold) * self._accel_factor
        else:
            accel = 1.0

        # Update velocity with acceleration, then damp
        self._vel_n = delta * accel
        self._vel_n *= self._damping   # momentum decay

        # Integrate velocity into position
        self._pos_n = np.clip(self._pos_n + self._vel_n, 0.0, 1.0)

        # Final EMA pass for micro-jitter removal
        smoothed = self._smooth.update(self._pos_n)
        return (float(smoothed[0]), float(smoothed[1]))

    def to_px(self, frame_w: int, frame_h: int, speed_mult: float = 1.0) -> tuple:
        """Convert current normalised position to pixel coordinates."""
        x = int(max(0, min(frame_w - 1, self._pos_n[0] * frame_w * speed_mult)))
        y = int(max(0, min(frame_h - 1, self._pos_n[1] * frame_h * speed_mult)))
        return (x, y)

    def reset(self):
        self._pos_n  = np.array([0.5, 0.5])
        self._vel_n  = np.array([0.0, 0.0])
        self._prev_n = np.array([0.5, 0.5])
        self._smooth.reset()


# ─── Glow / drawing helpers ───────────────────────────────────────────────────

def draw_glow_circle(img, center, radius: int, color, thickness: int = 2,
                     blur_kernel: int = 11, intensity: float = 2.0):
    """Draw a circle with a soft neon glow effect using addWeighted."""
    glow_layer = np.zeros_like(img)
    cv2.circle(glow_layer, center, radius, color, thickness)
    glow_layer = cv2.GaussianBlur(glow_layer, (blur_kernel, blur_kernel), 0)
    cv2.addWeighted(img, 1.0, glow_layer, intensity, 0, img)
    cv2.circle(img, center, radius, color, thickness)


def draw_glow_line(img, pt1, pt2, color, thickness: int = 2,
                   blur_kernel: int = 9, intensity: float = 1.8):
    """Draw a line with a soft neon glow."""
    glow_layer = np.zeros_like(img)
    cv2.line(glow_layer, pt1, pt2, color, thickness + 2)
    glow_layer = cv2.GaussianBlur(glow_layer, (blur_kernel, blur_kernel), 0)
    cv2.addWeighted(img, 1.0, glow_layer, intensity, 0, img)
    cv2.line(img, pt1, pt2, color, thickness)


def draw_glow_rect(img, pt1, pt2, color, thickness: int = 2,
                   radius: int = 12, blur_kernel: int = 11,
                   intensity: float = 1.8):
    """Draw a rounded rectangle with a neon glow."""
    glow_layer = np.zeros_like(img)
    _rounded_rect(glow_layer, pt1, pt2, color, thickness + 2, radius)
    glow_layer = cv2.GaussianBlur(glow_layer, (blur_kernel, blur_kernel), 0)
    cv2.addWeighted(img, 1.0, glow_layer, intensity, 0, img)
    _rounded_rect(img, pt1, pt2, color, thickness, radius)


def _rounded_rect(img, pt1, pt2, color, thickness, radius):
    """Helper: draw a rounded rectangle (no fill)."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    # Straight edges
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
    # Corners
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90,  color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90,  color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90,  color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90,  color, thickness)


def alpha_blend(background, overlay, alpha: float):
    """
    Blend overlay onto background with given alpha (0–1).
    Both must be same shape. Modifies background in-place.
    """
    cv2.addWeighted(overlay, alpha, background, 1 - alpha, 0, background)


# ─── Settings persistence ─────────────────────────────────────────────────────

def load_settings(defaults: dict) -> dict:
    """Load settings from JSON file, falling back to defaults for missing keys."""
    if not os.path.exists(SETTINGS_FILE):
        return defaults.copy()
    try:
        with open(SETTINGS_FILE, "r") as f:
            saved = json.load(f)
        merged = defaults.copy()
        merged.update(saved)
        return merged
    except (json.JSONDecodeError, IOError):
        return defaults.copy()


def save_settings(settings: dict):
    """Persist settings dict to JSON file."""
    try:
        with open(SETTINGS_FILE, "w") as f:
            json.dump(settings, f, indent=2)
    except IOError as e:
        print(f"[utils] Could not save settings: {e}")


# ─── Misc ─────────────────────────────────────────────────────────────────────

def clamp(value, lo, hi):
    """Clamp value between lo and hi."""
    return max(lo, min(hi, value))


def lerp(a, b, t: float):
    """Linear interpolation between a and b by factor t (0–1)."""
    return a + (b - a) * t


def point_in_rect(point, rect) -> bool:
    """
    Check if point (x, y) is inside rect (x1, y1, x2, y2).
    """
    x, y = point
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2
