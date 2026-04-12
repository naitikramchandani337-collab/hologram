# Quick diagnostic — shows raw camera + hand detection results
import cv2
import mediapipe as mp
import numpy as np

CAMERA_INDEX = 0
MODEL_PATH   = "models/hand_landmarker.task"

BaseOptions    = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.3,   # very low threshold for testing
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera opened:", cap.isOpened())
print("Show your hand — press Q to quit")
print("Watch terminal for detection output")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera read failed")
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result   = landmarker.detect(mp_image)

    frame_count += 1
    if frame_count % 10 == 0:
        n_hands = len(result.hand_landmarks) if result.hand_landmarks else 0
        print(f"[Frame {frame_count}] Hands detected: {n_hands}")
        if n_hands > 0:
            for i, hand in enumerate(result.hand_landmarks):
                tip = hand[8]   # index tip
                print(f"  Hand {i}: index_tip=({tip.x:.2f}, {tip.y:.2f})")

    # Draw landmarks directly
    if result.hand_landmarks:
        for hand_lms in result.hand_landmarks:
            for lm in hand_lms:
                px, py = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)

    # Show detection status
    n = len(result.hand_landmarks) if result.hand_landmarks else 0
    color = (0, 255, 0) if n > 0 else (0, 0, 255)
    cv2.putText(frame, f"Hands: {n}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
    cv2.putText(frame, "Show hand to camera", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)

    cv2.imshow("Hand Detection Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()
print("Done")
