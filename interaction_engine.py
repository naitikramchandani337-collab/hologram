# interaction_engine.py — Gesture → StateManager + computer_control actions

import os
import time
import pygame

import computer_control as cc

from config import (
    CURSOR_SPEED, CURSOR_SMOOTH_ALPHA,
    CURSOR_ACCEL_FACTOR, CURSOR_ACCEL_THRESHOLD, CURSOR_DAMPING,
    SOUND_ENABLED, SOUND_CLICK, SOUND_HOVER, SOUND_VOLUME,
    FRAME_WIDTH, FRAME_HEIGHT,
    SCREENS, MENU_ITEMS, SCREEN_ACTIONS,
    CUBE_ROTATION_SPEED,
)
from gesture_detection import (
    GestureResult,
    GESTURE_NONE, GESTURE_POINTING, GESTURE_PINCH,
    GESTURE_OPEN_PALM, GESTURE_FIST,
    GESTURE_SWIPE_LEFT, GESTURE_SWIPE_RIGHT,
    GESTURE_THUMBS_UP, GESTURE_PEACE,
)
from state_manager import SystemState, AppState
from ui_overlay import BTN_IDLE, BTN_HOVER, BTN_ACTIVE
from utils import AccelCursor, point_in_rect, clamp, lerp

# Map action button labels → computer_control functions
ACTION_MAP = {
    # Mouse
    "Left Click":    cc.left_click,
    "Right Click":   cc.right_click,
    "Scroll Up":     cc.scroll_up,
    "Scroll Down":   cc.scroll_down,
    "Screenshot":    lambda: cc.screenshot(),
    # Media
    "Play/Pause":    cc.media_play_pause,
    "Next Track":    cc.media_next,
    "Prev Track":    cc.media_prev,
    "Vol Up":        cc.volume_up,
    "Vol Down":      cc.volume_down,
    "Mute":          cc.volume_mute,
    # Apps
    "Browser":       cc.open_browser,
    "File Manager":  cc.open_file_manager,
    "Task Manager":  cc.open_task_manager,
    "Switch Win":    cc.switch_window,
    "Desktop":       cc.show_desktop,
    # System
    "Lock Screen":   cc.lock_screen,
    "Zoom In":       cc.zoom_in,
    "Zoom Out":      cc.zoom_out,
    "Copy":          cc.copy,
    "Paste":         cc.paste,
    "Undo":          cc.undo,
}


class InteractionEngine:
    """Reads GestureResult, mutates SystemState, fires OS actions."""

    def __init__(self, state: SystemState):
        self.state = state
        self._cursor = AccelCursor(
            accel_factor    = CURSOR_ACCEL_FACTOR,
            accel_threshold = CURSOR_ACCEL_THRESHOLD,
            damping         = CURSOR_DAMPING,
            smooth_alpha    = CURSOR_SMOOTH_ALPHA,
        )
        self._sounds: dict = {"click": None, "hover": None}
        self._init_sounds()
        self.cursor_speed = CURSOR_SPEED
        self._buttons_ref = []   # set by main.py via set_buttons()
        self._mouse_control_active = False   # True when Mouse screen is active

    # ── Public ────────────────────────────────────────────────────────────────

    def update(self, gesture: GestureResult | None, dt: float):
        s = self.state

        if not s.face_active:
            s.transition(AppState.STANDBY)
            s.gesture_name = GESTURE_NONE
            return

        if s.app_state == AppState.STANDBY:
            s.transition(AppState.IDLE)
            s.show_message("Hello, User — Hologram OS Online")

        if gesture is None:
            s.gesture_name = GESTURE_NONE
            s.transition(AppState.IDLE)
            return

        s.gesture_name = gesture.name
        s.gesture_conf = gesture.confidence
        s.is_held      = gesture.is_held

        current_screen = SCREENS[s.active_screen] if s.active_screen < len(SCREENS) else ""

        # ── Cursor follows index tip for ANY gesture (not just Pointing) ──────
        # This is the key fix — cursor always tracks the hand
        self._cursor.update(gesture.index_tip_n)
        s.cursor_pos = self._cursor.to_px(FRAME_WIDTH, FRAME_HEIGHT, self.cursor_speed)

        # ── Mouse screen: also move the real system mouse ─────────────────────
        if current_screen == "Mouse" and gesture.name == GESTURE_POINTING:
            nx, ny = gesture.index_tip_n
            try:
                cc.move_mouse(nx, ny)
            except Exception:
                pass

        # ── Reset button states ───────────────────────────────────────────────
        for k in s.button_states:
            s.button_states[k] = BTN_IDLE
        s.hovered_button = None
        s.active_button  = None

        # ── Hit test all buttons ──────────────────────────────────────────────
        s.hovered_button = self._hit_test(s.cursor_pos)
        if s.hovered_button:
            s.button_states[s.hovered_button] = BTN_HOVER
            self._on_hover(s.hovered_button)

        # ── Dispatch gesture ──────────────────────────────────────────────────
        self._dispatch(gesture, dt, current_screen)

        # ── Cube control (always active) ──────────────────────────────────────
        self._update_cube(gesture, dt)

    def set_buttons(self, buttons):
        """Called by main.py with all button objects (nav + action)."""
        self._buttons_ref = buttons

    # ── Dispatch ──────────────────────────────────────────────────────────────

    def _dispatch(self, g: GestureResult, dt: float, screen: str):
        s    = self.state
        name = g.name

        # ── Pinch = click / action ────────────────────────────────────────────
        if name == GESTURE_PINCH:
            if s.hovered_button and s.cooldown_ready("click"):
                self._fire_button(s.hovered_button)
            elif screen == "Mouse" and s.cooldown_ready("click"):
                # Pinch anywhere on mouse screen = left click
                try:
                    cc.left_click()
                    s.show_message("Left Click")
                except Exception:
                    pass
                s.mark_cooldown("click")

        # ── Peace = right click (mouse screen) ───────────────────────────────
        elif name == GESTURE_PEACE:
            if screen == "Mouse" and s.cooldown_ready("rclick"):
                try:
                    cc.right_click()
                    s.show_message("Right Click")
                except Exception:
                    pass
                s.mark_cooldown("rclick")

        # ── Fist = double click (mouse) or freeze cube ────────────────────────
        elif name == GESTURE_FIST:
            if screen == "Mouse" and s.cooldown_ready("dclick"):
                try:
                    cc.double_click()
                    s.show_message("Double Click")
                except Exception:
                    pass
                s.mark_cooldown("dclick")
            s.transition(AppState.DRAGGING)

        # ── Open palm = toggle nav menu visibility ────────────────────────────
        elif name == GESTURE_OPEN_PALM:
            if s.cooldown_ready("menu_toggle"):
                s.menu_visible = not s.menu_visible
                s.mark_cooldown("menu_toggle")
                s.show_message("Menu " + ("shown" if s.menu_visible else "hidden"))
                print(f"[Action] Menu toggled → {s.menu_visible}")

        # ── Swipe = change screen OR media control ────────────────────────────
        elif name == GESTURE_SWIPE_LEFT:
            if s.cooldown_ready("swipe"):
                if screen == "Media":
                    try:
                        cc.media_prev()
                        s.show_message("Previous Track")
                    except Exception:
                        pass
                else:
                    s.active_screen = (s.active_screen - 1) % len(SCREENS)
                    s.show_message(f"Panel: {SCREENS[s.active_screen]}")
                s.mark_cooldown("swipe")

        elif name == GESTURE_SWIPE_RIGHT:
            if s.cooldown_ready("swipe"):
                if screen == "Media":
                    try:
                        cc.media_next()
                        s.show_message("Next Track")
                    except Exception:
                        pass
                else:
                    s.active_screen = (s.active_screen + 1) % len(SCREENS)
                    s.show_message(f"Panel: {SCREENS[s.active_screen]}")
                s.mark_cooldown("swipe")

        # ── Hold = confirm ────────────────────────────────────────────────────
        elif g.is_held and s.hovered_button:
            s.transition(AppState.CONFIRM_MODE)
            s.active_button = s.hovered_button
            s.button_states[s.hovered_button] = BTN_ACTIVE
            if s.cooldown_ready("confirm"):
                self._fire_button(s.hovered_button)
                s.mark_cooldown("confirm")

        # ── Thumbs up = play/pause ────────────────────────────────────────────
        elif name == GESTURE_THUMBS_UP:
            if s.cooldown_ready("thumbs"):
                try:
                    cc.media_play_pause()
                    s.show_message("Play / Pause")
                except Exception:
                    s.show_message("Thumbs Up!")
                s.mark_cooldown("thumbs")

        else:
            if s.app_state not in (AppState.MENU_OPEN, AppState.CONFIRM_MODE):
                s.transition(AppState.IDLE)

    # ── Fire button action ────────────────────────────────────────────────────

    def _fire_button(self, label: str):
        s = self.state
        s.button_states[label] = BTN_ACTIVE
        s.active_button = label
        self._play("click")
        s.mark_cooldown("click")
        print(f"[Action] FIRED: {label}")

        # Nav button → switch screen
        if label in SCREENS:
            s.active_screen = SCREENS.index(label)
            s.show_message(f"Panel: {label}")
            return

        # Action button → run OS action
        fn = ACTION_MAP.get(label)
        if fn:
            try:
                result = fn()
                msg = f"{label}"
                if result:   # screenshot returns path
                    msg = f"Saved: {os.path.basename(str(result))}"
                s.show_message(msg)
                print(f"[Action] OK: {label}")
            except Exception as e:
                s.show_message(f"Error: {label}")
                print(f"[Action] FAILED {label}: {e}")

    # ── Cube control ──────────────────────────────────────────────────────────

    def _update_cube(self, g: GestureResult, dt: float):
        cube = self.state.cube
        name = g.name

        if name == GESTURE_OPEN_PALM:
            cube.vel_x = lerp(cube.vel_x, 0.0, 0.25)
            cube.vel_y = lerp(cube.vel_y, 0.0, 0.25)
        elif name == GESTURE_POINTING:
            cube.vel_x = lerp(cube.vel_x, g.hand_tilt_y * 150, 0.18)
            cube.vel_y = lerp(cube.vel_y, g.hand_tilt_x * 150, 0.18)
        elif name == GESTURE_PINCH:
            from config import PINCH_THRESHOLD
            ratio = clamp(g.pinch_dist / (PINCH_THRESHOLD * 3), 0.0, 1.0)
            cube.target_scale = lerp(2.0, 0.6, ratio)
            cube.vel_x = lerp(cube.vel_x, 0.0, 0.1)
            cube.vel_y = lerp(cube.vel_y, 0.0, 0.1)
        elif name == GESTURE_FIST:
            cube.vel_x *= 0.88
            cube.vel_y *= 0.88
        else:
            cube.vel_x = lerp(cube.vel_x, CUBE_ROTATION_SPEED * 18, 0.04)
            cube.vel_y = lerp(cube.vel_y, CUBE_ROTATION_SPEED * 28, 0.04)

        cube.angle_x += cube.vel_x * dt
        cube.angle_y += cube.vel_y * dt
        cube.scale    = lerp(cube.scale, cube.target_scale, 0.10)

    # ── Hit test ──────────────────────────────────────────────────────────────

    def _hit_test(self, cursor: tuple) -> str | None:
        if not self.state.menu_visible:
            return None
        for btn in self._buttons_ref:
            if point_in_rect(cursor, btn.rect):
                return btn.label
        return None

    def _on_hover(self, label: str):
        if label != getattr(self, "_last_hover", None):
            self._play("hover")
            self._last_hover = label

    # ── Sound ─────────────────────────────────────────────────────────────────

    def _init_sounds(self):
        if not SOUND_ENABLED:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            for key, path in [("click", SOUND_CLICK), ("hover", SOUND_HOVER)]:
                if os.path.exists(path):
                    snd = pygame.mixer.Sound(path)
                    snd.set_volume(SOUND_VOLUME)
                    self._sounds[key] = snd
        except Exception as e:
            print(f"[InteractionEngine] Sound init: {e}")

    def _play(self, key: str):
        snd = self._sounds.get(key)
        if snd:
            try:
                snd.play()
            except Exception:
                pass
