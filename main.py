import sys
import math
import random
import time
import os
import urllib.request
import wave
import struct

import cv2
import pygame

try:
    import mediapipe as mp
except ImportError:
    mp = None


# ===========================
# Configuration and constants
# ===========================

WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
FPS = 30

CAR_WIDTH = 70
CAR_HEIGHT = 120
CAR_COLOR = (0, 190, 255)  # bright cyan so it always pops on the road

ROAD_COLOR = (40, 40, 40)
ROAD_LINE_COLOR = (240, 240, 240)
BACKGROUND_COLOR = (10, 20, 30)  # darker blue-ish backdrop for better contrast

OBSTACLE_WIDTH = 60
OBSTACLE_HEIGHT = 100
OBSTACLE_COLOR = (200, 50, 50)

INITIAL_OBSTACLE_SPEED = 5
OBSTACLE_SPAWN_INTERVAL = 1200  # milliseconds
DIFFICULTY_INCREASE_INTERVAL = 7000  # milliseconds
SPEED_INCREASE_AMOUNT = 1

HAND_X_DEADZONE = 0.15  # middle 30% of the screen is neutral
HAND_SENSITIVITY = 12  # how fast the car moves per frame
CAR_SPEED = HAND_SENSITIVITY * FPS  # pixels per second (converted from per-frame tuning)

FONT_NAME = "arial"

# Road perspective settings
ROAD_TOP_WIDTH = WINDOW_WIDTH * 0.28
ROAD_BOTTOM_WIDTH = WINDOW_WIDTH * 0.78
ROAD_CENTER_X = WINDOW_WIDTH / 2

# Lane visuals
LANE_LINE_COLOR = (255, 255, 255)
LANE_LINE_THICKNESS = 6


# ===========================
# Hand tracking helper class
# ===========================

class HandTracker:
    """
    Tracks MediaPipe hand landmarks using the MediaPipe Tasks API.

    Why this implementation:
    Your installed `mediapipe` package does not include the usual `mp.solutions.hands`.
    The Tasks API works with `mp.tasks.vision.HandLandmarker`.

    This tracker reads the webcam, detects hands, and returns the normalized x
    position of landmark 9 (the center of the hand).
    """

    def __init__(self, enable_hand_tracking: bool = True, debug_window: bool = True):
        self.enabled = enable_hand_tracking and mp is not None
        self.debug_window = debug_window

        self.cap = None
        self.landmarker = None
        self.model_path = None

        if not self.enabled:
            return

        # ---------------------------
        # 1) Open webcam
        # ---------------------------
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # ---------------------------
        # 2) Ensure model exists
        # ---------------------------
        # The HandLandmarker task needs a model file. If it's missing, we download it.
        project_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(project_dir, "hand_landmarker.task")
        if not os.path.exists(self.model_path):
            self._download_model()

        # ---------------------------
        # 3) Create HandLandmarker
        # ---------------------------
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError("hand_landmarker.task not found and download failed")

            BaseOptions = mp.tasks.BaseOptions
            HandLandmarker = mp.tasks.vision.HandLandmarker
            HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self.model_path),
                num_hands=1,
                min_hand_detection_confidence=0.4,
                min_hand_presence_confidence=0.4,
                min_tracking_confidence=0.4,
            )
            options.running_mode = RunningMode.IMAGE  # simpler: detect() is blocking

            self.landmarker = HandLandmarker.create_from_options(options)
        except Exception:
            # If anything goes wrong (model download, API mismatch, etc.),
            # disable hand tracking so the game still runs via keyboard fallback.
            self.enabled = False

    def _download_model(self):
        candidate_urls = [
            # One of these will work; keep multiple to be robust.
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/task/hand_landmarker/float16/1/hand_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/task/hand_landmarker/float32/1/hand_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float32/1/hand_landmarker.task",
        ]

        last_err = None
        for url in candidate_urls:
            try:
                print("Downloading hand_landmarker model...")
                urllib.request.urlretrieve(url, self.model_path)
                return
            except Exception as e:
                last_err = e

        print("Model download failed. Hand tracking will be disabled.")
        if last_err is not None:
            print("Last error:", repr(last_err))

    def read(self):
        """
        Read a frame from the webcam and return:
        - frame_bgr: the OpenCV BGR image (for debugging / visualization)
        - hand_x: normalized x position of landmark 9 (0..1) or None
        """
        if not self.enabled or self.cap is None:
            return None, None

        ret, frame = self.cap.read()
        if not ret:
            return None, None

        if self.landmarker is None:
            return frame, None

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.landmarker.detect(mp_image)

        hand_x = None
        if result.hand_landmarks:
            # Each entry is a list of 21 landmarks. Landmark index 9 is the hand center.
            lm9 = result.hand_landmarks[0][9]
            hand_x = float(lm9.x)

        # Optional: show webcam window for debugging.
        # (If OpenCV GUI is not supported, we just disable the debug window silently.)
        if self.debug_window:
            try:
                cv2.imshow("Webcam - Gesture Control (Press Q to hide)", frame)
            except Exception:
                self.debug_window = False

        return frame, hand_x

    def release(self):
        """Release webcam and close OpenCV windows."""
        if self.cap is not None:
            self.cap.release()
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
        cv2.destroyAllWindows()


# ===========================
# Game helper functions
# ===========================


def ensure_car_image_asset():
    """
    Create a 'car.png' file automatically if it does not exist.
    The in-memory sprite drawing logic below is re-used here, then saved.
    """
    project_dir = os.path.dirname(os.path.abspath(__file__))
    car_path = os.path.join(project_dir, "car.png")
    if os.path.exists(car_path):
        return

    pygame.init()
    surf = pygame.Surface((CAR_WIDTH, CAR_HEIGHT), pygame.SRCALPHA)
    w, h = CAR_WIDTH, CAR_HEIGHT

    body_rect = pygame.Rect(int(w * 0.15), int(h * 0.2), int(w * 0.7), int(h * 0.6))
    pygame.draw.rect(surf, CAR_COLOR, body_rect, border_radius=10)

    roof_rect = pygame.Rect(int(w * 0.22), int(h * 0.08), int(w * 0.56), int(h * 0.3))
    pygame.draw.rect(surf, (230, 230, 240), roof_rect, border_radius=8)

    win_color = (180, 220, 255)
    front_window = pygame.Rect(int(w * 0.26), int(h * 0.10), int(w * 0.22), int(h * 0.18))
    back_window = pygame.Rect(int(w * 0.52), int(h * 0.10), int(w * 0.22), int(h * 0.18))
    pygame.draw.rect(surf, win_color, front_window, border_radius=5)
    pygame.draw.rect(surf, win_color, back_window, border_radius=5)

    headlight_color = (255, 255, 180)
    tail_color = (255, 80, 80)
    pygame.draw.rect(
        surf,
        headlight_color,
        pygame.Rect(int(w * 0.20), int(h * 0.02), int(w * 0.2), int(h * 0.05)),
        border_radius=3,
    )
    pygame.draw.rect(
        surf,
        headlight_color,
        pygame.Rect(int(w * 0.60), int(h * 0.02), int(w * 0.2), int(h * 0.05)),
        border_radius=3,
    )
    pygame.draw.rect(
        surf,
        tail_color,
        pygame.Rect(int(w * 0.20), int(h * 0.87), int(w * 0.2), int(h * 0.06)),
        border_radius=3,
    )
    pygame.draw.rect(
        surf,
        tail_color,
        pygame.Rect(int(w * 0.60), int(h * 0.87), int(w * 0.2), int(h * 0.06)),
        border_radius=3,
    )

    stripe_color = (255, 255, 255)
    pygame.draw.rect(
        surf,
        stripe_color,
        pygame.Rect(int(w * 0.16), int(h * 0.35), int(w * 0.68), int(h * 0.06)),
        border_radius=3,
    )

    pygame.image.save(surf, car_path)


def ensure_collision_sound_asset():
    """
    Create a short 'collision.wav' crash sound if it does not exist.
    Uses a simple synthesized noise burst (no external assets needed).
    """
    project_dir = os.path.dirname(os.path.abspath(__file__))
    sound_path = os.path.join(project_dir, "collision.wav")
    if os.path.exists(sound_path):
        return

    sample_rate = 44100
    duration_sec = 0.35
    num_samples = int(sample_rate * duration_sec)

    # White noise shaped by an exponential decay envelope.
    import random as _rnd

    with wave.open(sound_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)

        for i in range(num_samples):
            t = i / sample_rate
            envelope = math.exp(-8.0 * t)  # fast decay
            value = (_rnd.random() * 2.0 - 1.0) * envelope  # -1..1
            sample = int(max(-1.0, min(1.0, value)) * 32767)
            wf.writeframes(struct.pack("<h", sample))
def load_car_image():
    """
    Try to load a car image from 'car.png'.
    If it fails, create a simple but nicer-looking car sprite using shapes.
    """
    try:
        car_img = pygame.image.load("car.png").convert_alpha()
        car_img = pygame.transform.smoothscale(car_img, (CAR_WIDTH, CAR_HEIGHT))
        return car_img
    except Exception:
        # Procedurally draw a car sprite so the game still looks good.
        surf = pygame.Surface((CAR_WIDTH, CAR_HEIGHT), pygame.SRCALPHA)
        w, h = CAR_WIDTH, CAR_HEIGHT

        # Body
        body_rect = pygame.Rect(int(w * 0.15), int(h * 0.2), int(w * 0.7), int(h * 0.6))
        pygame.draw.rect(surf, CAR_COLOR, body_rect, border_radius=10)

        # Roof
        roof_rect = pygame.Rect(int(w * 0.22), int(h * 0.08), int(w * 0.56), int(h * 0.3))
        pygame.draw.rect(surf, (230, 230, 240), roof_rect, border_radius=8)

        # Windows
        win_color = (180, 220, 255)
        front_window = pygame.Rect(int(w * 0.26), int(h * 0.10), int(w * 0.22), int(h * 0.18))
        back_window = pygame.Rect(int(w * 0.52), int(h * 0.10), int(w * 0.22), int(h * 0.18))
        pygame.draw.rect(surf, win_color, front_window, border_radius=5)
        pygame.draw.rect(surf, win_color, back_window, border_radius=5)

        # Lights
        headlight_color = (255, 255, 180)
        tail_color = (255, 80, 80)
        pygame.draw.rect(
            surf,
            headlight_color,
            pygame.Rect(int(w * 0.20), int(h * 0.02), int(w * 0.2), int(h * 0.05)),
            border_radius=3,
        )
        pygame.draw.rect(
            surf,
            headlight_color,
            pygame.Rect(int(w * 0.60), int(h * 0.02), int(w * 0.2), int(h * 0.05)),
            border_radius=3,
        )
        pygame.draw.rect(
            surf,
            tail_color,
            pygame.Rect(int(w * 0.20), int(h * 0.87), int(w * 0.2), int(h * 0.06)),
            border_radius=3,
        )
        pygame.draw.rect(
            surf,
            tail_color,
            pygame.Rect(int(w * 0.60), int(h * 0.87), int(w * 0.2), int(h * 0.06)),
            border_radius=3,
        )

        # Side stripes
        stripe_color = (255, 255, 255)
        pygame.draw.rect(
            surf,
            stripe_color,
            pygame.Rect(int(w * 0.16), int(h * 0.35), int(w * 0.68), int(h * 0.06)),
            border_radius=3,
        )

        return surf


def draw_road(surface):
    """Draw a perspective road + moving dashed lane lines."""
    # Perspective factors: top is narrow, bottom is wide.
    top_left = ROAD_CENTER_X - ROAD_TOP_WIDTH / 2
    top_right = ROAD_CENTER_X + ROAD_TOP_WIDTH / 2
    bottom_left = ROAD_CENTER_X - ROAD_BOTTOM_WIDTH / 2
    bottom_right = ROAD_CENTER_X + ROAD_BOTTOM_WIDTH / 2

    # --- Road polygon ---
    pygame.draw.polygon(
        surface,
        ROAD_COLOR,
        [(top_left, 0), (top_right, 0), (bottom_right, WINDOW_HEIGHT), (bottom_left, WINDOW_HEIGHT)],
    )

    # --- Road edges highlight ---
    pygame.draw.line(surface, (90, 90, 90), (top_left, 0), (bottom_left, WINDOW_HEIGHT), 4)
    pygame.draw.line(surface, (90, 90, 90), (top_right, 0), (bottom_right, WINDOW_HEIGHT), 4)

    # --- Moving dashed line in the center ---
    # We use a global tick-based offset; y positions wrap for continuous movement.
    # (This makes the road feel alive even when the player is just driving.)
    t = pygame.time.get_ticks() / 1000.0
    segment_h = 38
    dash_h = 22
    offset = int((t * 250) % (segment_h + dash_h))

    # Draw several dashes so they cover the full screen
    y = -segment_h - offset
    while y < WINDOW_HEIGHT + segment_h:
        # Lane line shrinks slightly with perspective
        y_norm = max(0.0, min(1.0, y / WINDOW_HEIGHT))
        width_scale = y_norm  # 0 at top, 1 at bottom
        line_w = max(5, int((LANE_LINE_THICKNESS * (0.35 + 0.65 * width_scale))))

        x_center = ROAD_CENTER_X
        pygame.draw.rect(
            surface,
            LANE_LINE_COLOR,
            pygame.Rect(int(x_center - line_w // 2), int(y + (segment_h - dash_h)), line_w, dash_h),
            border_radius=3,
        )
        y += segment_h + dash_h


def road_bounds_at_y(y: float):
    """
    Returns (left_x, right_x) for the road at a given y position using linear
    interpolation between top and bottom road widths.
    """
    y_norm = y / WINDOW_HEIGHT
    if y_norm < 0.0:
        y_norm = 0.0
    if y_norm > 1.0:
        y_norm = 1.0

    road_width = ROAD_TOP_WIDTH + (ROAD_BOTTOM_WIDTH - ROAD_TOP_WIDTH) * y_norm
    left_x = ROAD_CENTER_X - road_width / 2
    right_x = ROAD_CENTER_X + road_width / 2
    return left_x, right_x


def create_obstacle():
    """Create a single falling obstacle represented by a pygame.Rect."""
    spawn_y = -OBSTACLE_HEIGHT

    # Pick one of 3 lanes based on the road width at the top.
    left, right = road_bounds_at_y(0)
    road_w = right - left
    lane_centers = [
        left + road_w * (0.1666 + i * 0.3333) for i in range(3)  # 1/6, 1/2, 5/6
    ]
    lane_center = random.choice(lane_centers)
    x = int(lane_center - OBSTACLE_WIDTH / 2)

    # Safety clamp
    x = max(int(left), min(int(right - OBSTACLE_WIDTH), x))
    rect = pygame.Rect(x, spawn_y, OBSTACLE_WIDTH, OBSTACLE_HEIGHT)
    return rect


def draw_text(surface, text, size, color, center):
    """Render text at a given position."""
    font = pygame.font.SysFont(FONT_NAME, size, bold=True)
    rendered = font.render(text, True, color)
    rect = rendered.get_rect(center=center)
    surface.blit(rendered, rect)


def draw_obstacle(surface, rect: pygame.Rect):
    """Draw obstacle with a slight shadow + rounded corners."""
    # Shadow
    pygame.draw.rect(surface, (0, 0, 0), (rect.x + 3, rect.y + 5, rect.w, rect.h), border_radius=10)
    # Main body
    pygame.draw.rect(surface, OBSTACLE_COLOR, rect, border_radius=12)
    # Glow / highlight strip
    highlight = rect.copy()
    highlight.y += int(rect.h * 0.12)
    highlight.h = max(1, int(rect.h * 0.18))
    pygame.draw.rect(surface, (255, 120, 120), highlight, border_radius=10)


def map_hand_x_to_movement(hand_x_norm: float) -> int:
    """
    Convert normalized hand x position to a movement direction:
    -1 = move left, 0 = neutral, 1 = move right.
    Includes a deadzone in the center to avoid jitter.
    """
    if hand_x_norm is None:
        return 0

    center = 0.5
    dx = hand_x_norm - center

    if abs(dx) < HAND_X_DEADZONE:
        return 0
    elif dx < 0:
        return -1
    else:
        return 1


def main():
    # --------------
    # Initialization
    # --------------
    pygame.init()
    pygame.mixer.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Gesture Controlled Racing Game")
    clock = pygame.time.Clock()

    # Auto-generate assets (car sprite + collision sound) on first run if missing
    ensure_car_image_asset()
    ensure_collision_sound_asset()

    # Load assets (car image + optional sound)
    car_image = load_car_image()
    collision_sound = None
    try:
        collision_sound = pygame.mixer.Sound("collision.wav")
    except Exception:
        collision_sound = None

    # Player car starting position
    car_x = WINDOW_WIDTH // 2 - CAR_WIDTH // 2
    car_y = WINDOW_HEIGHT - CAR_HEIGHT - 20
    car_rect = pygame.Rect(car_x, car_y, CAR_WIDTH, CAR_HEIGHT)
    car_pos_x = float(car_rect.x)

    # Obstacles and difficulty
    obstacles = []
    obstacle_speed = INITIAL_OBSTACLE_SPEED * FPS  # pixels per second
    obstacle_spawn_interval = OBSTACLE_SPAWN_INTERVAL  # start from base value, keep local copy
    last_spawn_time = pygame.time.get_ticks()
    last_difficulty_increase = pygame.time.get_ticks()

    # Score and game state
    score = 0.0
    start_time = pygame.time.get_ticks()
    game_state = "START"  # START, RUNNING, PAUSED, GAME_OVER

    # Hand tracking
    hand_tracker = HandTracker(enable_hand_tracking=True, debug_window=False)

    # For optional keyboard control when no hand detected
    use_keyboard_fallback = True

    # Cache hand input so we don't block the game loop on every frame
    last_hand_read = 0
    cached_hand_x_norm = None
    HAND_READ_INTERVAL_MS = 66  # ~15 FPS hand tracking

    # Main game loop
    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0  # seconds since last frame
        current_time = pygame.time.get_ticks()

        # -----------
        # Event loop
        # -----------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                # Start game from start screen
                if game_state == "START" and event.key == pygame.K_SPACE:
                    game_state = "RUNNING"
                    obstacles.clear()
                    obstacle_speed = INITIAL_OBSTACLE_SPEED * FPS
                    obstacle_spawn_interval = OBSTACLE_SPAWN_INTERVAL
                    last_spawn_time = current_time
                    last_difficulty_increase = current_time
                    car_rect.x = WINDOW_WIDTH // 2 - CAR_WIDTH // 2
                    car_pos_x = float(car_rect.x)
                    start_time = pygame.time.get_ticks()
                    score = 0.0
                    cached_hand_x_norm = None

                # Pause/resume
                if game_state == "RUNNING" and event.key == pygame.K_p:
                    game_state = "PAUSED"
                elif game_state == "PAUSED" and event.key == pygame.K_p:
                    game_state = "RUNNING"

                # Restart after game over
                if game_state == "GAME_OVER" and event.key == pygame.K_r:
                    # Reset game variables
                    obstacles.clear()
                    obstacle_speed = INITIAL_OBSTACLE_SPEED * FPS
                    obstacle_spawn_interval = OBSTACLE_SPAWN_INTERVAL
                    last_spawn_time = current_time
                    last_difficulty_increase = current_time
                    car_rect.x = WINDOW_WIDTH // 2 - CAR_WIDTH // 2
                    car_pos_x = float(car_rect.x)
                    score = 0.0
                    start_time = pygame.time.get_ticks()
                    cached_hand_x_norm = None
                    game_state = "RUNNING"

        # Allow closing webcam window with Q (only if debug window is enabled)
        if hand_tracker.enabled and hand_tracker.debug_window:
            if cv2.waitKey(1) & 0xFF == ord("q"):
                # Hide the OpenCV window but keep tracking
                cv2.destroyAllWindows()

        # ----------
        # Game logic
        # ----------
        if game_state == "RUNNING":
            # --- Hand tracking + car control ---
            hand_x_norm = cached_hand_x_norm
            if hand_tracker.enabled:
                if current_time - last_hand_read > HAND_READ_INTERVAL_MS:
                    _, hand_x_norm = hand_tracker.read()
                    cached_hand_x_norm = hand_x_norm
                    last_hand_read = current_time
                else:
                    hand_x_norm = cached_hand_x_norm

            move_dir = map_hand_x_to_movement(hand_x_norm)

            # Optional keyboard fallback (for testing without webcam)
            keys = pygame.key.get_pressed()
            if use_keyboard_fallback:
                if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                    move_dir = -1
                elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                    move_dir = 1

            car_pos_x += move_dir * CAR_SPEED * dt

            # Keep car inside the road (perspective bounds)
            left_bound, right_bound = road_bounds_at_y(car_rect.y)
            car_pos_x = max(left_bound, min((right_bound - CAR_WIDTH), car_pos_x))
            car_rect.x = int(car_pos_x)

            # --- Obstacle spawning ---
            if current_time - last_spawn_time > obstacle_spawn_interval:
                obstacles.append(create_obstacle())
                last_spawn_time = current_time

            # --- Increase difficulty over time ---
            if current_time - last_difficulty_increase > DIFFICULTY_INCREASE_INTERVAL:
                obstacle_speed += SPEED_INCREASE_AMOUNT * FPS
                # Slightly increase spawn frequency as well
                obstacle_spawn_interval = max(400, obstacle_spawn_interval - 80)
                last_difficulty_increase = current_time

            # --- Move obstacles ---
            for rect in obstacles:
                rect.y += obstacle_speed * dt

            # Remove obstacles that are off-screen
            obstacles = [rect for rect in obstacles if rect.y < WINDOW_HEIGHT + OBSTACLE_HEIGHT]

            # --- Collision detection ---
            for rect in obstacles:
                if car_rect.colliderect(rect):
                    game_state = "GAME_OVER"
                    if collision_sound is not None:
                        collision_sound.play()
                    break

            # --- Score update ---
            elapsed_ms = current_time - start_time
            score = elapsed_ms / 1000.0

        # -------------
        # Drawing stage
        # -------------
        screen.fill(BACKGROUND_COLOR)
        draw_road(screen)

        # Draw obstacles
        for rect in obstacles:
            draw_obstacle(screen, rect)

        # Draw car (image if available, otherwise rectangle)
        # Car shadow for depth
        shadow = pygame.Rect(
            car_rect.x + 10,
            car_rect.y + car_rect.h - 22,
            max(1, car_rect.w - 20),
            16,
        )
        pygame.draw.ellipse(screen, (0, 0, 0), shadow)
        if car_image is not None:
            screen.blit(car_image, car_rect)
        else:
            pygame.draw.rect(screen, CAR_COLOR, car_rect)

        # Draw top UI bar
        pygame.draw.rect(screen, (15, 15, 15), (0, 0, WINDOW_WIDTH, 60))
        pygame.draw.line(screen, (80, 80, 80), (0, 60), (WINDOW_WIDTH, 60), 2)

        # Draw score (top-left) and small title (top-center)
        draw_text(
            screen,
            f"Score: {score:.1f}",
            26,
            (255, 255, 255),
            (120, 30),
        )
        draw_text(
            screen,
            "Gesture Racing",
            24,
            (150, 220, 255),
            (WINDOW_WIDTH // 2, 30),
        )

        # Draw instructions / UI depending on game state
        if game_state == "START":
            draw_text(
                screen,
                "Gesture Controlled Racing Game",
                40,
                (255, 255, 0),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 - 80),
            )
            draw_text(
                screen,
                "Move hand left/right to steer",
                26,
                (255, 255, 255),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 - 20),
            )
            draw_text(
                screen,
                "Press SPACE to start",
                28,
                (0, 255, 0),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 40),
            )
            draw_text(
                screen,
                "Optional: use arrow keys A/D to test",
                22,
                (200, 200, 200),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 90),
            )
        elif game_state == "PAUSED":
            draw_text(
                screen,
                "PAUSED",
                50,
                (255, 255, 0),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2),
            )
            draw_text(
                screen,
                "Press P to resume",
                28,
                (255, 255, 255),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 50),
            )
        elif game_state == "GAME_OVER":
            draw_text(
                screen,
                "GAME OVER",
                60,
                (255, 0, 0),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 - 40),
            )
            draw_text(
                screen,
                f"Final Score: {score:.1f}",
                32,
                (255, 255, 255),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 10),
            )
            draw_text(
                screen,
                "Press R to restart or ESC to quit",
                26,
                (255, 255, 0),
                (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 60),
            )

        pygame.display.flip()

    # Cleanup
    hand_tracker.release()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()

