# hand_tracking.py — MediaPipe Tasks API hand detection (mediapipe >= 0.10)

import cv2
import mediapipe as mp
import numpy as np

from config import (
    MAX_HANDS, DETECTION_CONFIDENCE, TRACKING_CONFIDENCE,
    DEBUG_SHOW_LANDMARKS, DEBUG_SHOW_BOUNDING_BOX,
    COLOR_NEON_CYAN, COLOR_NEON_BLUE, COLOR_ACCENT,
)

# ─── Landmark indices (MediaPipe convention) ──────────────────────────────────
WRIST      = 0
THUMB_CMC  = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP  = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP   = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP  = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

# MediaPipe hand connections for drawing
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

_VisionRunningMode = mp.tasks.vision.RunningMode


class HandData:
    """Container for a single detected hand's data."""

    def __init__(self):
        self.landmarks   = []         # list of (x_px, y_px) — 21 points
        self.landmarks_n = []         # normalised (0–1) versions
        self.bbox        = (0,0,0,0)  # (x1, y1, x2, y2) in pixels
        self.hand_type   = "Right"
        self.confidence  = 0.0


class HandTracker:
    """
    Wraps MediaPipe Tasks HandLandmarker (mediapipe >= 0.10).
    Call process(frame) each loop; returns list[HandData].
    """

    MODEL_PATH = "models/hand_landmarker.task"

    def __init__(self):
        BaseOptions    = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.MODEL_PATH),
            running_mode=_VisionRunningMode.IMAGE,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=DETECTION_CONFIDENCE,
            min_hand_presence_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> list:
        """
        Detect hands in a BGR frame.
        Returns list[HandData] (empty if none found).
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect(mp_image)

        detected = []
        if not result.hand_landmarks:
            return detected

        for i, hand_lms in enumerate(result.hand_landmarks):
            data = HandData()

            # Hand type
            if result.handedness and i < len(result.handedness):
                cat = result.handedness[i][0]
                data.hand_type  = cat.category_name   # "Left" or "Right"
                data.confidence = cat.score

            # Extract landmarks
            xs, ys = [], []
            for lm in hand_lms:
                px, py = int(lm.x * w), int(lm.y * h)
                data.landmarks.append((px, py))
                data.landmarks_n.append((lm.x, lm.y))
                xs.append(px); ys.append(py)

            # Bounding box
            pad = 20
            data.bbox = (
                max(0, min(xs) - pad),
                max(0, min(ys) - pad),
                min(w, max(xs) + pad),
                min(h, max(ys) + pad),
            )

            detected.append(data)

            if DEBUG_SHOW_LANDMARKS:
                self._draw_landmarks(frame, data.landmarks)
            if DEBUG_SHOW_BOUNDING_BOX:
                self._draw_bbox(frame, data.bbox, data.hand_type)

        return detected

    def release(self):
        self._landmarker.close()

    # ── Drawing ───────────────────────────────────────────────────────────────

    def _draw_landmarks(self, frame: np.ndarray, landmarks: list):
        """Draw hologram-style skeleton."""
        for a, b in HAND_CONNECTIONS:
            if a < len(landmarks) and b < len(landmarks):
                cv2.line(frame, landmarks[a], landmarks[b], COLOR_NEON_BLUE, 1)
        for pt in landmarks:
            cv2.circle(frame, pt, 3, COLOR_NEON_CYAN, -1)

    def _draw_bbox(self, frame: np.ndarray, bbox: tuple, label: str):
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_ACCENT, 1)
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ACCENT, 1)


# ─── Convenience accessors ────────────────────────────────────────────────────

def get_landmark(hand: HandData, index: int):
    return hand.landmarks[index]

def get_landmark_n(hand: HandData, index: int):
    return hand.landmarks_n[index]
