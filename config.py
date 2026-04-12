# config.py — Central configuration and constants for the Gesture Hologram Interface

# ─── Camera ───────────────────────────────────────────────────────────────────
CAMERA_INDEX        = 0
FRAME_WIDTH         = 1280
FRAME_HEIGHT        = 720
TARGET_FPS          = 30

# ─── Processing vs Display resolution (upgrade #7) ───────────────────────────
# Hand tracking runs on PROC resolution; output is upscaled to FRAME size.
# Lower PROC = faster FPS. 640×360 is a good balance.
PROC_WIDTH          = 480
PROC_HEIGHT         = 270

# ─── MediaPipe Hand Tracking ──────────────────────────────────────────────────
MAX_HANDS           = 2
DETECTION_CONFIDENCE  = 0.7
TRACKING_CONFIDENCE   = 0.7

# ─── Gesture Thresholds (overridable via calibration) ─────────────────────────
PINCH_THRESHOLD     = 0.04   # tighter — only real pinch triggers (thumb+index nearly touching)
HOLD_DURATION       = 1.0
SWIPE_MIN_DISTANCE  = 0.15
SWIPE_MAX_FRAMES    = 15
GESTURE_SMOOTH_ALPHA = 0.5
CONFIDENCE_THRESHOLD = 0.75  # minimum gesture confidence to act on

# ─── Gesture Buffer ───────────────────────────────────────────────────────────
GESTURE_BUFFER_SIZE   = 5     # frames of history required to confirm a gesture
GESTURE_CONFIRM_RATIO = 0.60  # fraction of buffer that must agree (3/5)

# ─── Cooldown ─────────────────────────────────────────────────────────────────
ACTION_COOLDOWN_MS    = 350   # minimum ms between any repeated action

# ─── Face detection interval ──────────────────────────────────────────────────
FACE_CHECK_INTERVAL   = 8     # run face detection every N frames (saves CPU)

# ─── Cursor — acceleration + damping (upgrade #2) ────────────────────────────
CURSOR_SPEED          = 1.0   # base multiplier
CURSOR_SMOOTH_ALPHA   = 0.20  # EMA base smoothing (lower = smoother)
CURSOR_ACCEL_FACTOR   = 3.5   # how much large movements amplify speed
CURSOR_ACCEL_THRESHOLD = 0.04 # normalised delta above which acceleration kicks in
CURSOR_DAMPING        = 0.75  # velocity damping per frame (0=instant stop, 1=no damping)

# ─── UI / Hologram Style ──────────────────────────────────────────────────────
# Colours are BGR for OpenCV
COLOR_NEON_CYAN     = (255, 230, 0)     # primary glow
COLOR_NEON_BLUE     = (255, 80,  20)    # secondary
COLOR_ACCENT        = (200, 255, 100)   # highlights
COLOR_WHITE         = (255, 255, 255)
COLOR_BLACK         = (0,   0,   0)
COLOR_PANEL_BG      = (20,  10,  5)     # near-black panel fill

PANEL_ALPHA         = 0.55   # transparency of UI panels (0=invisible, 1=opaque)
GLOW_BLUR_KERNEL    = 11     # kernel size for glow blur effect (must be odd)
GLOW_INTENSITY      = 2.0    # multiplier applied after blur

FONT                = 0      # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_SM       = 0.55
FONT_SCALE_MD       = 0.80
FONT_SCALE_LG       = 1.20
FONT_THICKNESS      = 2

# ─── UI Layout ────────────────────────────────────────────────────────────────
# Screens / panels — each is a full interactive panel
SCREENS = ["Mouse", "Media", "Apps", "System", "3D View"]
MENU_ITEMS = SCREENS   # alias so existing code still works

BUTTON_WIDTH        = 210
BUTTON_HEIGHT       = 52
BUTTON_SPACING      = 14
MENU_ORIGIN_X       = 30
MENU_ORIGIN_Y       = 140

# Panel action buttons per screen  (label → computer_control function name)
SCREEN_ACTIONS = {
    "Mouse":  ["Left Click", "Right Click", "Scroll Up", "Scroll Down", "Screenshot"],
    "Media":  ["Play/Pause", "Next Track", "Prev Track", "Vol Up", "Vol Down", "Mute"],
    "Apps":   ["Browser", "File Manager", "Task Manager", "Switch Win", "Desktop"],
    "System": ["Lock Screen", "Zoom In", "Zoom Out", "Copy", "Paste", "Undo"],
    "3D View": [],   # no action buttons — gesture-only 3D panel
}

# ─── Cube (bonus 3-D object) ──────────────────────────────────────────────────
CUBE_CENTER_X       = 0.75   # normalised screen position
CUBE_CENTER_Y       = 0.50
CUBE_SIZE           = 90     # half-edge length in pixels
CUBE_ROTATION_SPEED = 1.5    # degrees per frame (base)

# ─── Face Detection ───────────────────────────────────────────────────────────
FACE_ACTIVATION     = False  # set True to require face to activate UI
FACE_CONFIDENCE     = 0.5

# ─── Sound ────────────────────────────────────────────────────────────────────
SOUND_ENABLED       = True
SOUND_CLICK         = "assets/click.wav"
SOUND_HOVER         = "assets/hover.wav"
SOUND_VOLUME        = 0.6    # 0.0 – 1.0

# ─── Calibration / Persistence ────────────────────────────────────────────────
SETTINGS_FILE       = "settings.json"
CALIBRATION_FRAMES  = 60     # frames to collect during calibration

# ─── Debug — split into visuals vs logs (upgrade #8) ─────────────────────────
# Visuals: drawn onto the frame
DEBUG_SHOW_FPS          = True
DEBUG_SHOW_LANDMARKS    = True
DEBUG_SHOW_GESTURE_NAME = True
DEBUG_SHOW_BOUNDING_BOX = False
DEBUG_SHOW_CURSOR_TRAIL = True   # show last N cursor positions as fading dots
DEBUG_SHOW_APP_STATE    = True   # show state machine label in HUD

# Logs: printed to terminal
DEBUG_LOG_STATE_CHANGES = False  # print state transitions
DEBUG_LOG_GESTURES      = True   # print every confirmed gesture
DEBUG_LOG_FPS_DROP      = False  # warn when FPS drops below threshold
DEBUG_FPS_WARN_THRESHOLD = 12    # FPS below this triggers a log warning

# ─── UI Effects (upgrade #4) ──────────────────────────────────────────────────
UI_FLICKER_ENABLED      = True   # random brightness flicker on panels
UI_FLICKER_INTENSITY    = 0.04   # max alpha variation per flicker tick
UI_GLOW_PULSE_SPEED     = 2.0    # Hz — glow breathes at this frequency
UI_GLOW_PULSE_DEPTH     = 0.35   # 0–1 amplitude of glow pulse
UI_SCANLINE_SCROLL_SPEED = 12    # pixels per second scanline vertical drift
CURSOR_TRAIL_LENGTH     = 8      # number of trail positions to keep
