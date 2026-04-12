# ui_overlay.py — Multi-panel hologram UI renderer. Pure renderer — reads SystemState only.

import cv2
import numpy as np
import math
import time
import random

from config import (
    FRAME_WIDTH, FRAME_HEIGHT,
    COLOR_NEON_CYAN, COLOR_NEON_BLUE, COLOR_ACCENT, COLOR_WHITE,
    COLOR_PANEL_BG, PANEL_ALPHA, GLOW_BLUR_KERNEL,
    FONT, FONT_SCALE_SM, FONT_SCALE_MD, FONT_SCALE_LG, FONT_THICKNESS,
    SCREENS, MENU_ITEMS, SCREEN_ACTIONS,
    BUTTON_WIDTH, BUTTON_HEIGHT, BUTTON_SPACING,
    MENU_ORIGIN_X, MENU_ORIGIN_Y,
    CUBE_CENTER_X, CUBE_CENTER_Y, CUBE_SIZE,
    DEBUG_SHOW_FPS, DEBUG_SHOW_GESTURE_NAME, DEBUG_SHOW_APP_STATE,
    DEBUG_SHOW_CURSOR_TRAIL,
    UI_FLICKER_ENABLED, UI_FLICKER_INTENSITY,
    UI_GLOW_PULSE_SPEED, UI_GLOW_PULSE_DEPTH,
    UI_SCANLINE_SCROLL_SPEED,
)
from utils import draw_glow_circle, draw_glow_line, draw_glow_rect, alpha_blend, lerp

BTN_IDLE   = "idle"
BTN_HOVER  = "hover"
BTN_ACTIVE = "active"

# Panel content area (right of nav menu)
PANEL_X = MENU_ORIGIN_X + BUTTON_WIDTH + 50
PANEL_Y = 80
PANEL_W = FRAME_WIDTH - PANEL_X - 20
PANEL_H = FRAME_HEIGHT - PANEL_Y - 60

# Action button grid inside panel
ACT_BTN_W = 190
ACT_BTN_H = 48
ACT_BTN_COLS = 2
ACT_BTN_GAP  = 14


class Button:
    """Visual button with animation state."""

    def __init__(self, label: str, x: int, y: int, w: int = BUTTON_WIDTH, h: int = BUTTON_HEIGHT):
        self.label = label
        self.rect  = (x, y, x + w, y + h)
        self.state = BTN_IDLE
        self._anim = 0.0

    def tick(self, dt: float):
        target = 0.0 if self.state == BTN_IDLE else 1.0
        self._anim += (target - self._anim) * min(1.0, dt * 8)

    @property
    def color(self):
        if self.state == BTN_ACTIVE:
            return COLOR_ACCENT
        if self.state == BTN_HOVER:
            t = self._anim
            return tuple(int(COLOR_NEON_CYAN[i] + (COLOR_ACCENT[i] - COLOR_NEON_CYAN[i]) * t) for i in range(3))
        return COLOR_NEON_CYAN


class HologramUI:
    """Renders the full hologram UI from SystemState."""

    def __init__(self):
        # Nav buttons (left sidebar — screen switcher)
        self.buttons: list[Button] = self._build_nav_buttons()
        # Action buttons (right panel — per-screen actions)
        self.action_buttons: list[Button] = []
        self._last_screen = -1

        self._last_time       = time.time()
        self._scanline_offset = 0.0
        self._glow_phase      = 0.0
        self._flicker_val     = 0.0
        self._mouse_trail     = []   # for mouse panel visualisation

    # ── Public ────────────────────────────────────────────────────────────────

    def render(self, frame: np.ndarray, state):
        now = time.time()
        dt  = now - self._last_time
        self._last_time = now

        # Advance effect timers
        self._scanline_offset = (self._scanline_offset + UI_SCANLINE_SCROLL_SPEED * dt) % 6.0
        self._glow_phase = (self._glow_phase + UI_GLOW_PULSE_SPEED * dt * math.tau) % math.tau
        if UI_FLICKER_ENABLED:
            self._flicker_val = random.uniform(-UI_FLICKER_INTENSITY, UI_FLICKER_INTENSITY)
        pulse = 1.0 + math.sin(self._glow_phase) * UI_GLOW_PULSE_DEPTH

        # Rebuild action buttons when screen changes
        if state.active_screen != self._last_screen:
            self._rebuild_action_buttons(state.active_screen)
            self._last_screen = state.active_screen

        # Sync nav button states
        for btn in self.buttons:
            btn.state = state.button_states.get(btn.label, BTN_IDLE)
            if SCREENS[state.active_screen] == btn.label:
                btn.state = BTN_ACTIVE
            btn.tick(dt)

        # Sync action button states
        for btn in self.action_buttons:
            btn.state = state.button_states.get(btn.label, BTN_IDLE)
            btn.tick(dt)

        state.tick_message(dt)

        if state.cursor_pos != (0, 0):
            state.cursor_trail.append(state.cursor_pos)

        if state.face_active:
            self._scanlines(frame)
            self._draw_nav(frame, state, pulse)
            self._draw_panel(frame, state, pulse)
            self._assistant(frame, state)

        self._cursor(frame, state.cursor_pos, state.gesture_name, state.cursor_trail)
        self._hud(frame, state)

    def all_buttons(self) -> list:
        """Return all hittable buttons (nav + action)."""
        return self.buttons + self.action_buttons

    # ── Nav sidebar ───────────────────────────────────────────────────────────

    def _draw_nav(self, frame: np.ndarray, state, pulse: float):
        """Left sidebar with screen switcher buttons."""
        px1 = MENU_ORIGIN_X - 10
        py1 = MENU_ORIGIN_Y - 35
        px2 = MENU_ORIGIN_X + BUTTON_WIDTH + 10
        py2 = MENU_ORIGIN_Y + len(SCREENS) * (BUTTON_HEIGHT + BUTTON_SPACING) + 10

        ov = frame.copy()
        cv2.rectangle(ov, (px1, py1), (px2, py2), COLOR_PANEL_BG, -1)
        alpha_blend(frame, ov, max(0.1, PANEL_ALPHA + self._flicker_val))

        draw_glow_rect(frame, (px1, py1), (px2, py2), COLOR_NEON_BLUE, 1, 12, GLOW_BLUR_KERNEL, 1.1 * pulse)

        cv2.putText(frame, "HOLO OS", (MENU_ORIGIN_X, MENU_ORIGIN_Y - 12),
                    FONT, FONT_SCALE_SM, COLOR_NEON_CYAN, 1)

        for btn in self.buttons:
            self._draw_btn(frame, btn, pulse, active_fill=(SCREENS[state.active_screen] == btn.label))

    def _draw_btn(self, frame, btn: Button, pulse: float, active_fill: bool = False):
        x1, y1, x2, y2 = btn.rect
        color = btn.color

        if btn.state != BTN_IDLE or active_fill:
            ov = frame.copy()
            fill_color = COLOR_ACCENT if active_fill else color
            cv2.rectangle(ov, (x1, y1), (x2, y2), fill_color, -1)
            alpha_blend(frame, ov, 0.18 if active_fill else 0.12 * btn._anim)

        gi = (1.0 + btn._anim * 0.8) * (pulse if btn.state != BTN_IDLE else 1.0)
        draw_glow_rect(frame, (x1, y1), (x2, y2), color, 1, 8, 9, gi)

        tc = COLOR_WHITE if (btn.state == BTN_ACTIVE or active_fill) else color
        cv2.putText(frame, btn.label, (x1 + 12, y1 + BUTTON_HEIGHT // 2 + 6),
                    FONT, FONT_SCALE_SM, tc, 1)

        if active_fill:
            draw_glow_circle(frame, (x1 + 6, y1 + BUTTON_HEIGHT // 2), 4, COLOR_ACCENT, -1, 7, 2.0)

    # ── Panel (right content area) ────────────────────────────────────────────

    def _draw_panel(self, frame: np.ndarray, state, pulse: float):
        screen = SCREENS[state.active_screen] if state.active_screen < len(SCREENS) else ""

        # Panel background
        ov = frame.copy()
        cv2.rectangle(ov, (PANEL_X, PANEL_Y), (PANEL_X + PANEL_W, PANEL_Y + PANEL_H), COLOR_PANEL_BG, -1)
        alpha_blend(frame, ov, max(0.1, PANEL_ALPHA * 0.8 + self._flicker_val))
        draw_glow_rect(frame, (PANEL_X, PANEL_Y), (PANEL_X + PANEL_W, PANEL_Y + PANEL_H),
                       COLOR_NEON_CYAN, 1, 14, GLOW_BLUR_KERNEL, 1.0 * pulse)

        # Panel title
        cv2.putText(frame, screen.upper(), (PANEL_X + 16, PANEL_Y + 32),
                    FONT, FONT_SCALE_LG, COLOR_NEON_CYAN, FONT_THICKNESS)
        tw = len(screen) * int(FONT_SCALE_LG * 18)
        draw_glow_line(frame, (PANEL_X + 16, PANEL_Y + 40),
                       (PANEL_X + 16 + tw, PANEL_Y + 40), COLOR_NEON_BLUE, 1, 7, 1.4)

        # Per-screen content
        if screen == "Mouse":
            self._panel_mouse(frame, state, pulse)
        elif screen == "Media":
            self._panel_media(frame, state, pulse)
        elif screen == "Apps":
            self._panel_apps(frame, state, pulse)
        elif screen == "System":
            self._panel_system(frame, state, pulse)
        elif screen == "3D View":
            self._panel_3d(frame, state, pulse)

    # ── Mouse panel ───────────────────────────────────────────────────────────

    def _panel_mouse(self, frame, state, pulse):
        # Mini touchpad visualisation
        pad_x, pad_y = PANEL_X + 16, PANEL_Y + 60
        pad_w, pad_h = 260, 180
        ov = frame.copy()
        cv2.rectangle(ov, (pad_x, pad_y), (pad_x + pad_w, pad_y + pad_h), (10, 20, 10), -1)
        alpha_blend(frame, ov, 0.5)
        draw_glow_rect(frame, (pad_x, pad_y), (pad_x + pad_w, pad_y + pad_h),
                       COLOR_NEON_CYAN, 1, 8, 9, 0.8)
        cv2.putText(frame, "TOUCHPAD", (pad_x + 80, pad_y + 20),
                    FONT, FONT_SCALE_SM, COLOR_NEON_CYAN, 1)

        # Draw cursor dot on mini-pad
        cx, cy = state.cursor_pos
        if cx > 0:
            import pyautogui
            sw, sh = pyautogui.size()
            mx = int(pad_x + (cx / FRAME_WIDTH) * pad_w)
            my = int(pad_y + (cy / FRAME_HEIGHT) * pad_h)
            mx = max(pad_x + 4, min(pad_x + pad_w - 4, mx))
            my = max(pad_y + 4, min(pad_y + pad_h - 4, my))
            draw_glow_circle(frame, (mx, my), 5, COLOR_ACCENT, -1, 7, 2.0)

        # Gesture hint
        hints = [
            "Point  → Move mouse",
            "Pinch  → Left click",
            "Peace  → Right click",
            "Fist   → Double click",
            "Swipe  → Scroll",
        ]
        for i, h in enumerate(hints):
            cv2.putText(frame, h, (pad_x + pad_w + 20, pad_y + 30 + i * 26),
                        FONT, FONT_SCALE_SM, COLOR_NEON_BLUE, 1)

        # Action buttons
        self._draw_action_buttons(frame, pulse)

    # ── Media panel ───────────────────────────────────────────────────────────

    def _panel_media(self, frame, state, pulse):
        # Animated waveform visualisation
        cx = PANEL_X + PANEL_W // 2
        cy = PANEL_Y + 130
        t  = time.time()
        for i in range(30):
            bx = PANEL_X + 20 + i * 14
            h  = int(20 + 18 * abs(math.sin(t * 3 + i * 0.4)))
            col_t = (math.sin(t * 2 + i * 0.3) + 1) / 2
            col = tuple(int(COLOR_NEON_BLUE[j] + (COLOR_NEON_CYAN[j] - COLOR_NEON_BLUE[j]) * col_t) for j in range(3))
            cv2.rectangle(frame, (bx, cy - h), (bx + 8, cy + h), col, -1)

        cv2.putText(frame, "NOW PLAYING", (PANEL_X + 16, PANEL_Y + 175),
                    FONT, FONT_SCALE_SM, COLOR_ACCENT, 1)

        hints = [
            "Pinch  → Play/Pause",
            "Swipe R→ Next track",
            "Swipe L→ Prev track",
            "Point Up → Vol Up",
            "Point Dn → Vol Down",
        ]
        for i, h in enumerate(hints):
            cv2.putText(frame, h, (PANEL_X + 16, PANEL_Y + 210 + i * 24),
                        FONT, FONT_SCALE_SM, COLOR_NEON_BLUE, 1)

        self._draw_action_buttons(frame, pulse)

    # ── Apps panel ────────────────────────────────────────────────────────────

    def _panel_apps(self, frame, state, pulse):
        icons = [
            ("Browser",  (255, 100, 50)),
            ("Files",    (100, 255, 100)),
            ("Tasks",    (255, 200, 50)),
            ("Switch",   (100, 200, 255)),
            ("Desktop",  (200, 100, 255)),
        ]
        gx, gy = PANEL_X + 20, PANEL_Y + 65
        for i, (name, col) in enumerate(icons):
            ix = gx + (i % 3) * 110
            iy = gy + (i // 3) * 100
            draw_glow_circle(frame, (ix + 30, iy + 30), 28, col, 2, 9, 0.8)
            cv2.putText(frame, name, (ix + 4, iy + 72),
                        FONT, FONT_SCALE_SM, col, 1)

        self._draw_action_buttons(frame, pulse)

    # ── System panel ──────────────────────────────────────────────────────────

    def _panel_system(self, frame, state, pulse):
        # System info
        import psutil
        try:
            cpu  = psutil.cpu_percent(interval=None)
            ram  = psutil.virtual_memory().percent
        except Exception:
            cpu, ram = 0, 0

        # CPU bar
        bx, by = PANEL_X + 16, PANEL_Y + 65
        bw = 280
        cv2.putText(frame, f"CPU  {cpu:.0f}%", (bx, by), FONT, FONT_SCALE_SM, COLOR_NEON_CYAN, 1)
        cv2.rectangle(frame, (bx, by + 8), (bx + bw, by + 22), (30, 30, 30), -1)
        cpu_col = (50, 200, 50) if cpu < 60 else (50, 200, 200) if cpu < 85 else (50, 50, 220)
        cv2.rectangle(frame, (bx, by + 8), (bx + int(bw * cpu / 100), by + 22), cpu_col, -1)

        # RAM bar
        by2 = by + 40
        cv2.putText(frame, f"RAM  {ram:.0f}%", (bx, by2), FONT, FONT_SCALE_SM, COLOR_NEON_CYAN, 1)
        cv2.rectangle(frame, (bx, by2 + 8), (bx + bw, by2 + 22), (30, 30, 30), -1)
        ram_col = (50, 200, 50) if ram < 60 else (50, 200, 200) if ram < 85 else (50, 50, 220)
        cv2.rectangle(frame, (bx, by2 + 8), (bx + int(bw * ram / 100), by2 + 22), ram_col, -1)

        hints = ["Pinch btn → Run action", "Hold → Confirm"]
        for i, h in enumerate(hints):
            cv2.putText(frame, h, (bx, by2 + 50 + i * 22), FONT, FONT_SCALE_SM, COLOR_NEON_BLUE, 1)

        self._draw_action_buttons(frame, pulse)

    # ── 3D View panel ─────────────────────────────────────────────────────────

    def _panel_3d(self, frame, state, pulse):
        """Gesture-controlled 3D cube + sphere + pyramid."""
        cx = PANEL_X + PANEL_W // 2
        cy = PANEL_Y + PANEL_H // 2 + 20

        self._draw_cube_3d(frame, state.cube, cx, cy, pulse)

        # Gesture hints
        hints = [
            "Point  → Rotate cube",
            "Pinch  → Zoom",
            "Fist   → Freeze",
            "Palm   → Pause spin",
        ]
        for i, h in enumerate(hints):
            cv2.putText(frame, h, (PANEL_X + 16, PANEL_Y + PANEL_H - 90 + i * 22),
                        FONT, FONT_SCALE_SM, COLOR_NEON_BLUE, 1)

    def _draw_cube_3d(self, frame, cube, cx, cy, pulse):
        s = CUBE_SIZE * cube.scale * 1.2

        verts = np.array([
            [-1,-1,-1],[ 1,-1,-1],[ 1, 1,-1],[-1, 1,-1],
            [-1,-1, 1],[ 1,-1, 1],[ 1, 1, 1],[-1, 1, 1],
        ], dtype=float) * s

        ax = math.radians(cube.angle_x)
        ay = math.radians(cube.angle_y)
        az = math.radians(cube.angle_x * 0.3)

        Rx = np.array([[1,0,0],[0,math.cos(ax),-math.sin(ax)],[0,math.sin(ax),math.cos(ax)]])
        Ry = np.array([[math.cos(ay),0,math.sin(ay)],[0,1,0],[-math.sin(ay),0,math.cos(ay)]])
        Rz = np.array([[math.cos(az),-math.sin(az),0],[math.sin(az),math.cos(az),0],[0,0,1]])
        rotated = (Rz @ Ry @ Rx @ verts.T).T

        fov = 400
        proj, depths = [], []
        for v in rotated:
            z = v[2] + fov
            proj.append((int(cx + fov * v[0] / z), int(cy + fov * v[1] / z)))
            depths.append(v[2])

        z_min, z_max = min(depths), max(depths)
        z_range = max(z_max - z_min, 1.0)

        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        for a, b in edges:
            dt = ((depths[a] + depths[b]) / 2 - z_min) / z_range
            col = tuple(int(COLOR_NEON_BLUE[i] + (COLOR_NEON_CYAN[i] - COLOR_NEON_BLUE[i]) * dt) for i in range(3))
            draw_glow_line(frame, proj[a], proj[b], col, 1, 7, 1.0 + dt * 0.8 * pulse)

        for i, p in enumerate(proj):
            dt = (depths[i] - z_min) / z_range
            draw_glow_circle(frame, p, max(2, int(2 + dt * 3)), COLOR_ACCENT, -1, 5, 1.5)

        ring_r = int(CUBE_SIZE * cube.scale * 0.85)
        draw_glow_circle(frame, (cx, cy), ring_r, COLOR_NEON_CYAN, 1, 9, 0.4 * pulse)

    # ── Action buttons ────────────────────────────────────────────────────────

    def _draw_action_buttons(self, frame, pulse: float):
        for btn in self.action_buttons:
            x1, y1, x2, y2 = btn.rect
            color = btn.color

            if btn.state != BTN_IDLE and btn._anim > 0.01:
                ov = frame.copy()
                cv2.rectangle(ov, (x1, y1), (x2, y2), color, -1)
                alpha_blend(frame, ov, 0.15 * btn._anim)

            gi = (1.0 + btn._anim * 0.7) * (pulse if btn.state != BTN_IDLE else 1.0)
            draw_glow_rect(frame, (x1, y1), (x2, y2), color, 1, 6, 9, gi)

            tc = COLOR_WHITE if btn.state == BTN_ACTIVE else color
            cv2.putText(frame, btn.label, (x1 + 10, y1 + ACT_BTN_H // 2 + 5),
                        FONT, FONT_SCALE_SM, tc, 1)

    # ── Cursor ────────────────────────────────────────────────────────────────

    def _cursor(self, frame, pos, gesture, trail=None):
        if DEBUG_SHOW_CURSOR_TRAIL and trail:
            trail_list = list(trail)
            n = len(trail_list)
            for i, tp in enumerate(trail_list[:-1]):
                ar = (i + 1) / n
                col = tuple(int(c * ar) for c in COLOR_NEON_CYAN)
                draw_glow_circle(frame, tp, max(1, int(3 * ar)), col, -1, 5, 0.3 * ar)

        if pos == (0, 0):
            return
        x, y = pos
        if gesture == "Pinch":
            draw_glow_circle(frame, (x, y), 10, COLOR_ACCENT, -1, 9, 2.2)
        elif gesture == "Peace":
            draw_glow_circle(frame, (x, y), 8, (100, 255, 100), 2, 9, 2.0)
        elif gesture == "Fist":
            draw_glow_circle(frame, (x, y), 10, (50, 50, 220), -1, 9, 2.0)
        else:
            draw_glow_circle(frame, (x, y), 6, COLOR_NEON_CYAN, 1, 9, 2.0)
            draw_glow_line(frame, (x - 14, y), (x + 14, y), COLOR_NEON_CYAN, 1, 7, 1.4)
            draw_glow_line(frame, (x, y - 14), (x, y + 14), COLOR_NEON_CYAN, 1, 7, 1.4)

    # ── Scanlines ─────────────────────────────────────────────────────────────

    def _scanlines(self, frame):
        ov = frame.copy()
        offset = int(self._scanline_offset)
        for y in range(-offset % 6, FRAME_HEIGHT, 6):
            cv2.line(ov, (0, y), (FRAME_WIDTH, y), (0, 0, 0), 1)
        alpha_blend(frame, ov, 0.07)

    # ── Assistant message ─────────────────────────────────────────────────────

    def _assistant(self, frame, state):
        if state.assistant_alpha <= 0.01:
            return
        alpha = state.assistant_alpha
        y = FRAME_HEIGHT - 38
        x = FRAME_WIDTH  // 2 - 220
        ov = frame.copy()
        cv2.rectangle(ov, (x - 10, y - 28), (x + 450, y + 10), COLOR_PANEL_BG, -1)
        alpha_blend(frame, ov, PANEL_ALPHA * alpha)
        color = tuple(int(c * alpha) for c in COLOR_NEON_CYAN)
        cv2.putText(frame, f"  {state.assistant_msg}", (x, y), FONT, FONT_SCALE_MD, color, FONT_THICKNESS)

    # ── HUD ───────────────────────────────────────────────────────────────────

    def _hud(self, frame, state):
        x, y = FRAME_WIDTH - 260, 28

        if DEBUG_SHOW_FPS:
            from config import DEBUG_FPS_WARN_THRESHOLD
            fc = (0,200,80) if state.fps >= 25 else (0,200,200) if state.fps >= DEBUG_FPS_WARN_THRESHOLD else (50,50,220)
            cv2.putText(frame, f"FPS: {state.fps:.1f}", (x, y), FONT, FONT_SCALE_SM, fc, 1)
            y += 22

        if DEBUG_SHOW_GESTURE_NAME:
            cv2.putText(frame, f"Gesture: {state.gesture_name}", (x, y), FONT, FONT_SCALE_SM, COLOR_ACCENT, 1)
            y += 22

        if DEBUG_SHOW_APP_STATE:
            from state_manager import AppState
            sc = {AppState.STANDBY:(80,80,200), AppState.IDLE:COLOR_NEON_CYAN,
                  AppState.MENU_OPEN:COLOR_ACCENT, AppState.DRAGGING:(100,200,255),
                  AppState.CONFIRM_MODE:(50,255,200)}.get(state.app_state, COLOR_WHITE)
            cv2.putText(frame, f"State: {state.app_state.name}", (x, y), FONT, FONT_SCALE_SM, sc, 1)

    # ── Builders ──────────────────────────────────────────────────────────────

    @staticmethod
    def _build_nav_buttons() -> list:
        btns = []
        for i, label in enumerate(SCREENS):
            y = MENU_ORIGIN_Y + i * (BUTTON_HEIGHT + BUTTON_SPACING)
            btns.append(Button(label, MENU_ORIGIN_X, y))
        return btns

    def _rebuild_action_buttons(self, screen_idx: int):
        """Build action buttons for the current screen's actions."""
        self.action_buttons.clear()
        screen = SCREENS[screen_idx] if screen_idx < len(SCREENS) else ""
        actions = SCREEN_ACTIONS.get(screen, [])

        start_x = PANEL_X + 16
        start_y = PANEL_Y + PANEL_H - (len(actions) // ACT_BTN_COLS + 1) * (ACT_BTN_H + ACT_BTN_GAP) - 10

        for i, label in enumerate(actions):
            col = i % ACT_BTN_COLS
            row = i // ACT_BTN_COLS
            bx  = start_x + col * (ACT_BTN_W + ACT_BTN_GAP)
            by  = start_y + row * (ACT_BTN_H + ACT_BTN_GAP)
            self.action_buttons.append(Button(label, bx, by, ACT_BTN_W, ACT_BTN_H))
