# state_manager.py — Central application state machine
# All logic flows through here; UI only reads state, never decides it.

import time
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional
from collections import deque

from config import MENU_ITEMS, ACTION_COOLDOWN_MS, CURSOR_TRAIL_LENGTH, DEBUG_LOG_STATE_CHANGES, SCREENS, SCREEN_ACTIONS


class AppState(Enum):
    STANDBY      = auto()   # no face detected — system sleeping
    IDLE         = auto()   # face present, no gesture
    MENU_OPEN    = auto()   # floating menu is visible
    DRAGGING     = auto()   # fist held — future drag support
    CONFIRM_MODE = auto()   # hold gesture over a button — awaiting confirm


@dataclass
class CubeState:
    """All data the UI needs to render the interactive cube."""
    angle_x:  float = 0.0
    angle_y:  float = 0.0
    angle_z:  float = 0.0
    scale:    float = 1.0          # 0.5 – 2.0 (pinch zoom)
    target_scale: float = 1.0     # lerp target
    # Gesture-driven velocity (degrees/frame)
    vel_x:    float = 0.0
    vel_y:    float = 0.0


@dataclass
class SystemState:
    """Single source of truth for the entire application."""

    # ── App lifecycle ─────────────────────────────────────────────────────────
    app_state:      AppState = AppState.STANDBY
    face_active:    bool     = False
    fps:            float    = 0.0

    # ── Cursor ────────────────────────────────────────────────────────────────
    cursor_pos:     tuple    = (0, 0)   # pixel (x, y)
    cursor_trail:   deque    = field(
        default_factory=lambda: deque(maxlen=CURSOR_TRAIL_LENGTH)
    )

    # ── Gesture ───────────────────────────────────────────────────────────────
    gesture_name:   str      = "None"
    gesture_conf:   float    = 0.0
    is_held:        bool     = False

    # ── Menu / buttons ────────────────────────────────────────────────────────
    menu_visible:   bool     = True
    active_screen:  int      = 0
    button_states:  dict     = field(default_factory=lambda: {
        label: "idle" for label in list(MENU_ITEMS) + [
            a for actions in SCREEN_ACTIONS.values() for a in actions
        ]
    })
    hovered_button: Optional[str] = None
    active_button:  Optional[str] = None

    # ── Cube ──────────────────────────────────────────────────────────────────
    cube: CubeState = field(default_factory=CubeState)

    # ── Assistant message ─────────────────────────────────────────────────────
    assistant_msg:   str   = ""
    assistant_alpha: float = 0.0
    assistant_timer: float = 0.0

    # ── Cooldown tracking (per action key) ───────────────────────────────────
    _cooldowns: dict = field(default_factory=dict, repr=False)

    # ─────────────────────────────────────────────────────────────────────────

    def transition(self, new_state: AppState):
        """Change app state with optional log."""
        if new_state != self.app_state:
            if DEBUG_LOG_STATE_CHANGES:
                print(f"[State] {self.app_state.name} → {new_state.name}")
            self.app_state = new_state

    def show_message(self, text: str, duration: float = 2.5):
        self.assistant_msg   = text
        self.assistant_timer = duration
        self.assistant_alpha = 1.0

    def cooldown_ready(self, key: str) -> bool:
        """Return True if enough time has passed since last action `key`."""
        now = time.time() * 1000  # ms
        last = self._cooldowns.get(key, 0.0)
        return (now - last) >= ACTION_COOLDOWN_MS

    def mark_cooldown(self, key: str):
        self._cooldowns[key] = time.time() * 1000

    def tick_message(self, dt: float):
        """Advance assistant message fade timer."""
        if self.assistant_timer > 0:
            self.assistant_timer -= dt
            self.assistant_alpha  = min(1.0, self.assistant_timer)
        else:
            self.assistant_alpha = max(0.0, self.assistant_alpha - dt * 0.5)
