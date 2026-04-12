# main.py — Entry point. Orchestrates the pipeline:
#   Camera → HandTracker → GestureDetector → InteractionEngine → StateManager → HologramUI

import cv2
import mediapipe as mp
import numpy as np
import pygame
import sys
import time

from config import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, TARGET_FPS,
    PROC_WIDTH, PROC_HEIGHT,
    FACE_ACTIVATION, FACE_CONFIDENCE, FACE_CHECK_INTERVAL,
    CALIBRATION_FRAMES, PINCH_THRESHOLD, CURSOR_SPEED,
    COLOR_NEON_CYAN, COLOR_ACCENT, FONT, FONT_SCALE_MD,
    DEBUG_LOG_FPS_DROP, DEBUG_FPS_WARN_THRESHOLD,
)
from hand_tracking      import HandTracker
from gesture_detection  import GestureDetector, GESTURE_NONE
from state_manager      import SystemState, AppState
from interaction_engine import InteractionEngine
from ui_overlay         import HologramUI
from utils              import FPSCounter, load_settings, save_settings

DEFAULT_SETTINGS = {
    "pinch_threshold": PINCH_THRESHOLD,
    "cursor_speed":    CURSOR_SPEED,
}


# ─── Face activator ───────────────────────────────────────────────────────────

class FaceActivator:
    """Uses MediaPipe Tasks FaceDetector (mediapipe >= 0.10)."""

    MODEL_PATH = "models/face_detector.tflite"

    def __init__(self):
        BaseOptions   = mp.tasks.BaseOptions
        FaceDetector  = mp.tasks.vision.FaceDetector
        FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
        VisionRunningMode   = mp.tasks.vision.RunningMode

        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=self.MODEL_PATH),
            running_mode=VisionRunningMode.IMAGE,
            min_detection_confidence=FACE_CONFIDENCE,
        )
        self._detector = FaceDetector.create_from_options(options)

    def face_present(self, frame: np.ndarray) -> bool:
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self._detector.detect(mp_image)
        return bool(result.detections)

    def release(self):
        self._detector.close()


# ─── Calibration ──────────────────────────────────────────────────────────────

def run_calibration(cap, settings: dict) -> dict:
    print("[Calibration] Starting...")
    tracker  = HandTracker()
    detector = GestureDetector()
    phase, samples = "pinch", []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        hands = tracker.process(frame)
        gesture_name = GESTURE_NONE

        if hands:
            result = detector.update(hands[0])
            gesture_name = result.name

            if phase == "pinch":
                samples.append(result.pinch_dist)
                if len(samples) >= CALIBRATION_FRAMES:
                    settings["pinch_threshold"] = float(np.mean(samples) * 0.85)
                    print(f"[Calibration] Pinch → {settings['pinch_threshold']:.4f}")
                    samples.clear()
                    phase = "speed"

            elif phase == "speed":
                samples.append(result.index_tip_n[0])
                if len(samples) >= CALIBRATION_FRAMES:
                    spread = max(samples) - min(samples)
                    settings["cursor_speed"] = float(
                        max(0.5, min(2.0, 1.0 / (spread + 0.01) * 0.3))
                    )
                    print(f"[Calibration] Speed → {settings['cursor_speed']:.3f}")
                    phase = "done"

        msgs = {
            "pinch": "CALIBRATION: Perform a PINCH gesture repeatedly",
            "speed": "CALIBRATION: Move index finger left and right",
            "done":  "CALIBRATION COMPLETE — press any key",
        }
        cv2.putText(frame, msgs[phase], (40, 60), FONT, FONT_SCALE_MD, COLOR_NEON_CYAN, 2)
        cv2.putText(frame, f"Gesture: {gesture_name}", (40, 100), FONT, FONT_SCALE_MD, COLOR_ACCENT, 1)

        bar_w = int((len(samples) / CALIBRATION_FRAMES) * 400)
        cv2.rectangle(frame, (40, 120), (440, 140), (40, 40, 40), -1)
        cv2.rectangle(frame, (40, 120), (40 + bar_w, 140), COLOR_NEON_CYAN, -1)

        cv2.imshow("Hologram — Calibration", frame)
        key = cv2.waitKey(1) & 0xFF
        if phase == "done" or key == ord("q"):
            break

    tracker.release()
    save_settings(settings)
    print("[Calibration] Saved.")
    return settings


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    pygame.init()
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

    settings = load_settings(DEFAULT_SETTINGS)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)

    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Check CAMERA_INDEX in config.py")
        sys.exit(1)

    if "--calibrate" in sys.argv:
        settings = run_calibration(cap, settings)

    # ── Initialise pipeline ───────────────────────────────────────────────────
    state    = SystemState()
    tracker  = HandTracker()
    detectors = [GestureDetector(), GestureDetector()]
    ui       = HologramUI()
    engine   = InteractionEngine(state)
    engine.set_buttons(ui.all_buttons())     # nav + action buttons for hit-test
    engine.cursor_speed = settings.get("cursor_speed", CURSOR_SPEED)

    face_activator = FaceActivator() if FACE_ACTIVATION else None
    fps_counter    = FPSCounter()
    frame_idx      = 0
    last_time      = time.time()

    print("[INFO] Running. Keys: q=quit  c=calibrate  d=toggle landmarks")

    while True:
        ret, frame = cap.read()
        if not ret:
            # Retry a few times before giving up
            retries = 0
            while not ret and retries < 5:
                retries += 1
                ret, frame = cap.read()
            if not ret:
                print("[ERROR] Frame capture failed after retries.")
                break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        now = time.time()
        dt  = now - last_time
        last_time = now
        state.fps = fps_counter.tick()

        # FPS drop warning (upgrade #8 debug logs)
        if DEBUG_LOG_FPS_DROP and state.fps > 0 and state.fps < DEBUG_FPS_WARN_THRESHOLD:
            print(f"[Perf] FPS drop: {state.fps:.1f}")

        # ── Face detection (throttled, runs on small frame to save CPU) ────────
        if face_activator:
            if frame_idx % FACE_CHECK_INTERVAL == 0:
                small = cv2.resize(frame, (PROC_WIDTH, PROC_HEIGHT))
                state.face_active = face_activator.face_present(small)
        else:
            state.face_active = True

        # ── Hand tracking — runs on FULL resolution for reliable detection ────
        # Landmarks are normalised (0-1) so they map correctly to display frame
        hands = tracker.process(frame)

        # ── Gesture detection ─────────────────────────────────────────────────
        primary = None
        for i, hand in enumerate(hands[:2]):
            result = detectors[i].update(hand)
            if i == 0:
                primary = result

        for i in range(len(hands), 2):
            detectors[i].reset()

        # ── Interaction engine → mutates state ────────────────────────────────
        engine.update(primary if state.face_active else None, dt)

        # Refresh button list after screen may have changed
        engine.set_buttons(ui.all_buttons())

        # ── Render ────────────────────────────────────────────────────────────
        ui.render(frame, state)

        cv2.imshow("Gesture Hologram Interface", frame)
        frame_idx += 1

        # ── Keys ──────────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            settings = run_calibration(cap, settings)
            engine.cursor_speed = settings.get("cursor_speed", CURSOR_SPEED)
        elif key == ord("d"):
            import config
            config.DEBUG_SHOW_LANDMARKS = not config.DEBUG_SHOW_LANDMARKS

    # ── Cleanup ───────────────────────────────────────────────────────────────
    tracker.release()
    if face_activator:
        face_activator.release()
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()
    print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()
