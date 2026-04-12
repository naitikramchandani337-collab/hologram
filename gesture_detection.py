# gesture_detection.py — Reliable gesture detection with buffer confirmation

import time
import numpy as np
from collections import deque, Counter

from config import (
    PINCH_THRESHOLD, HOLD_DURATION,
    SWIPE_MIN_DISTANCE, SWIPE_MAX_FRAMES,
    GESTURE_SMOOTH_ALPHA, GESTURE_BUFFER_SIZE, GESTURE_CONFIRM_RATIO,
    DEBUG_LOG_GESTURES,
)
from hand_tracking import (
    HandData,
    THUMB_TIP, THUMB_IP, THUMB_MCP,
    INDEX_TIP, INDEX_PIP, INDEX_MCP,
    MIDDLE_TIP, MIDDLE_PIP,
    RING_TIP,   RING_PIP,
    PINKY_TIP,  PINKY_PIP,
    WRIST,
)
from utils import EMAFilter

# ─── Gesture names ────────────────────────────────────────────────────────────
GESTURE_NONE        = "None"
GESTURE_POINTING    = "Pointing"
GESTURE_PINCH       = "Pinch"
GESTURE_OPEN_PALM   = "Open Palm"
GESTURE_FIST        = "Fist"
GESTURE_SWIPE_LEFT  = "Swipe Left"
GESTURE_SWIPE_RIGHT = "Swipe Right"
GESTURE_PEACE       = "Peace"
GESTURE_THUMBS_UP   = "Thumbs Up"


class GestureResult:
    __slots__ = ("name", "confidence", "finger_states",
                 "pinch_dist", "index_tip_n", "wrist_n",
                 "is_held", "hand_tilt_x", "hand_tilt_y")

    def __init__(self):
        self.name          = GESTURE_NONE
        self.confidence    = 0.0
        self.finger_states = [False] * 5
        self.pinch_dist    = 1.0
        self.index_tip_n   = (0.5, 0.5)
        self.wrist_n       = (0.5, 0.9)
        self.is_held       = False
        self.hand_tilt_x   = 0.0
        self.hand_tilt_y   = 0.0


class GestureDetector:
    def __init__(self):
        self._lm_filters    = [EMAFilter(GESTURE_SMOOTH_ALPHA) for _ in range(21)]
        self._gesture_buf   = deque(maxlen=GESTURE_BUFFER_SIZE)
        self._swipe_history = deque(maxlen=SWIPE_MAX_FRAMES)
        self._hold_gesture  = GESTURE_NONE
        self._hold_start    = 0.0

    # ── Public ────────────────────────────────────────────────────────────────

    def update(self, hand: HandData) -> GestureResult:
        result = GestureResult()

        # 1. Smooth landmarks in normalised space
        lms = [self._lm_filters[i].update(lm) for i, lm in enumerate(hand.landmarks_n)]

        # 2. Index tip (normalised) — cursor always follows this
        result.index_tip_n = (float(lms[INDEX_TIP][0]), float(lms[INDEX_TIP][1]))
        result.wrist_n     = (float(lms[WRIST][0]),     float(lms[WRIST][1]))

        # 3. Hand tilt for cube (wrist → middle MCP vector)
        wx, wy   = lms[WRIST]
        mmx, mmy = lms[9]
        result.hand_tilt_x = float(np.clip((mmx - wx) * 4, -1, 1))
        result.hand_tilt_y = float(np.clip((mmy - wy) * 4, -1, 1))

        # 4. Finger states — all in normalised space
        result.finger_states = self._finger_states(lms)

        # 5. Pinch distance (normalised 0–1, diagonal of unit square = √2)
        tx, ty = lms[THUMB_TIP]
        ix, iy = lms[INDEX_TIP]
        result.pinch_dist = ((tx - ix)**2 + (ty - iy)**2)**0.5 / 1.4142

        # 6. Raw classification
        raw, conf = self._classify(result.finger_states, result.pinch_dist, lms)

        # 7. Swipe override
        swipe = self._detect_swipe(lms[INDEX_TIP][0])
        if swipe != GESTURE_NONE:
            raw, conf = swipe, 0.95

        # 8. Buffer vote — require consistent gesture over N frames
        self._gesture_buf.append(raw)
        confirmed = self._vote()

        result.name       = confirmed
        result.confidence = conf if confirmed == raw else 0.5

        # 9. Hold detection
        result.is_held = self._detect_hold(confirmed)

        return result

    def reset(self):
        for f in self._lm_filters:
            f.reset()
        self._gesture_buf.clear()
        self._swipe_history.clear()
        self._hold_gesture = GESTURE_NONE
        self._hold_start   = 0.0

    # ── Finger states ─────────────────────────────────────────────────────────

    def _finger_states(self, lms) -> list:
        """
        Returns [thumb, index, middle, ring, pinky] — True = extended.
        Uses normalised coords so resolution doesn't matter.
        """
        states = [False] * 5

        # Thumb: tip x < IP x means extended (for right hand, mirrored cam)
        states[0] = float(lms[THUMB_TIP][0]) < float(lms[THUMB_IP][0])

        # Fingers: tip y < PIP y means extended (smaller y = higher on screen)
        for i, (tip, pip) in enumerate([
            (INDEX_TIP,  INDEX_PIP),
            (MIDDLE_TIP, MIDDLE_PIP),
            (RING_TIP,   RING_PIP),
            (PINKY_TIP,  PINKY_PIP),
        ]):
            states[i + 1] = float(lms[tip][1]) < float(lms[pip][1])

        return states

    # ── Classification ────────────────────────────────────────────────────────

    def _classify(self, fs, pinch_dist, lms) -> tuple:
        thumb, index, middle, ring, pinky = fs

        # --- Pinch: ONLY when thumb and index are genuinely close ---
        # Also require that index finger is NOT fully extended (bent toward thumb)
        if pinch_dist < PINCH_THRESHOLD and not index:
            return GESTURE_PINCH, 1.0 - (pinch_dist / PINCH_THRESHOLD) * 0.2

        # --- Open palm: all 5 fingers extended ---
        if all(fs):
            return GESTURE_OPEN_PALM, 0.95

        # --- Fist: no fingers extended ---
        if not any(fs):
            return GESTURE_FIST, 0.95

        # --- Pointing: only index up ---
        if index and not middle and not ring and not pinky:
            return GESTURE_POINTING, 0.92

        # --- Peace: index + middle up ---
        if index and middle and not ring and not pinky:
            return GESTURE_PEACE, 0.90

        # --- Thumbs up: only thumb extended ---
        if thumb and not index and not middle and not ring and not pinky:
            return GESTURE_THUMBS_UP, 0.90

        return GESTURE_NONE, 0.5

    # ── Buffer vote ───────────────────────────────────────────────────────────

    def _vote(self) -> str:
        """Confirm gesture only when >= GESTURE_CONFIRM_RATIO of buffer agrees."""
        if len(self._gesture_buf) < GESTURE_BUFFER_SIZE:
            # While buffer is filling, return the most recent raw gesture
            # so the cursor starts moving immediately
            return self._gesture_buf[-1] if self._gesture_buf else GESTURE_NONE

        counts = Counter(self._gesture_buf)
        top, top_count = counts.most_common(1)[0]
        if top_count / GESTURE_BUFFER_SIZE >= GESTURE_CONFIRM_RATIO:
            if DEBUG_LOG_GESTURES and top != GESTURE_NONE:
                print(f"[Gesture] {top}  ({top_count}/{GESTURE_BUFFER_SIZE})")
            return top
        return GESTURE_NONE

    # ── Swipe ─────────────────────────────────────────────────────────────────

    def _detect_swipe(self, index_x_n) -> str:
        self._swipe_history.append(float(index_x_n))
        if len(self._swipe_history) < SWIPE_MAX_FRAMES // 2:
            return GESTURE_NONE
        delta = float(self._swipe_history[-1]) - float(self._swipe_history[0])
        if delta < -SWIPE_MIN_DISTANCE:
            self._swipe_history.clear()
            return GESTURE_SWIPE_LEFT
        if delta > SWIPE_MIN_DISTANCE:
            self._swipe_history.clear()
            return GESTURE_SWIPE_RIGHT
        return GESTURE_NONE

    # ── Hold ──────────────────────────────────────────────────────────────────

    def _detect_hold(self, gesture: str) -> bool:
        now = time.time()
        if gesture != self._hold_gesture or gesture == GESTURE_NONE:
            self._hold_gesture = gesture
            self._hold_start   = now
            return False
        return (now - self._hold_start) >= HOLD_DURATION
