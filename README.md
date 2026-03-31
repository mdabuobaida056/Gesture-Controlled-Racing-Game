# Gesture Controlled Racing Game

This is a simple **gesture-controlled racing game** built with **Python**, **OpenCV**, **MediaPipe**, and **Pygame**.  
You steer the car left and right by moving your hand in front of the webcam.

---

## 1. Features

- Hand tracking with **MediaPipe Hands**
- Uses landmark **9** (center of the hand) to control horizontal movement
- Pygame window **800×600** with road-style background
- Player car at the bottom center (image or rectangle fallback)
- Falling obstacles with increasing speed and spawn rate
- Time-based score display
- Game states: **Start**, **Running**, **Paused**, **Game Over**
- Optional sound effect on collision
- Keyboard fallback controls for testing without webcam

---

## 2. Requirements

Install from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Included packages:

- `opencv-python`
- `mediapipe`
- `pygame`

You also need:

- Python 3.8+ recommended
- A working webcam

---

## 3. Project Structure

All logic is inside a single file as requested:

- `main.py` – hand tracking, game logic, drawing, and UI
- `requirements.txt` – Python dependencies
- (Optional) `car.png` – player car image
- (Optional) `collision.wav` – collision sound effect

If `car.png` or `collision.wav` are missing, the game will still run:

- Car is drawn as a colored rectangle
- No sound is played on collision

---

## 4. How to Run

1. Open a terminal in the project folder:

   ```bash
   cd "C:\Users\MD ABUOBAIDA\OneDrive\Desktop\hand gasturer game"
   ```

2. (Optional but recommended) Create and activate a virtual environment.

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the game:

   ```bash
   python main.py
   ```

---

## 5. Controls

- **Gesture control (webcam + hand):**
  - Move hand to the **left** → car moves left
  - Move hand to the **right** → car moves right
  - Keep hand near the **center** → car stays in lane

- **Keyboard fallback (for testing):**
  - Move left: `LEFT` arrow or `A`
  - Move right: `RIGHT` arrow or `D`

- **Game keys:**
  - Start: `SPACE` (from start screen)
  - Pause / Resume: `P`
  - Restart (after game over): `R`
  - Quit: `ESC` or close the game window

- **Webcam debug window:**
  - Shows OpenCV feed with MediaPipe landmarks
  - Press `Q` while that window is active to close just the webcam preview

---

## 6. How It Works (High Level)

- `HandTracker` class:
  - Uses MediaPipe Hands to process webcam frames
  - Extracts landmark 9 (center of the hand) and returns its normalized x-position

- Movement logic:
  - Normalized x (`0` = left, `1` = right) is divided into three zones:
    - Left zone → movement direction = -1
    - Right zone → movement direction = +1
    - Middle zone (deadzone) → movement = 0

- Game loop (Pygame, 30 FPS):
  - Reads hand position and updates car x-position
  - Spawns and moves falling obstacles
  - Checks for collisions with the car
  - Updates time-based score
  - Draws road, car, obstacles, score, and UI text

---

## 7. Troubleshooting

- **No webcam / camera not detected:**
  - Make sure no other program is using the webcam.
  - Test the camera with a simple OpenCV script if needed.

- **MediaPipe not installed:**
  - Hand tracking will be disabled if `mediapipe` cannot be imported.
  - Reinstall with:

    ```bash
    pip install mediapipe
    ```

- **Game runs slowly:**
  - Close other heavy applications.
  - Ensure you are using Python 64-bit.
  - Lower screen resolution or comment out the OpenCV `imshow` if needed.

---

Enjoy experimenting with the **Gesture Controlled Racing Game** and feel free to extend it with new levels, power-ups, or visual effects!

