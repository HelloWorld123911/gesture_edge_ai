"""
Gesture Control System with Edge AI (Python 3.14 Compatible)
-------------------------------------------------------------
This script uses a USB camera and MediaPipe to detect hand gestures
and prints the recognized gesture. All processing is done locally
to preserve privacy and reduce latency, fitting the Edge AI theme.

Supported gestures:
- open_palm (confirm/start)
- fist (stop/pause)
- swipe_left (previous/decrease)
- swipe_right (next/increase)
"""

import cv2
import mediapipe as mp
import sys
import time
from collections import deque

# ================= PYTHON 3.14 MONKEY PATCH =================
# Inject the old-style 'solutions' API so our existing code works.
import mediapipe.python.solutions.hands as mp_hands_module
import types
# Create a dummy module to hold the old API
solutions_dummy = types.ModuleType("solutions")
solutions_dummy.hands = mp_hands_module
solutions_dummy.drawing_utils = mp_hands_module.drawing_utils
mp.solutions = solutions_dummy
# =============================================================

# ================= CONFIGURATION =================
# Swipe detection: these values are more sensitive now
SWIPE_THRESH = 25          # minimum horizontal movement in pixels to trigger swipe
SWIPE_FRAMES = 6           # number of frames to detect a swipe (lower = faster response)
SWIPE_COOLDOWN = 8         # frames to wait before detecting another swipe (avoids double triggers)
# =================================================

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ------------------ GESTURE RECOGNITION ------------------
def get_hand_landmarks(image):
    """Return the landmarks of the first detected hand, or None."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if results.multi_hand_landmarks:
        return results.multi_hand_landmarks[0]
    return None

def is_open_palm(landmarks, image_shape):
    """Check if the hand is open (at least 4 fingers extended)."""
    h, w = image_shape[:2]
    tips = [4, 8, 12, 16, 20]          # thumb, index, middle, ring, pinky tips
    pip_joints = [3, 6, 10, 14, 18]    # corresponding PIP joints
    count = 0
    for tip, pip in zip(tips, pip_joints):
        # finger is extended if tip is higher (smaller y) than PIP joint
        if landmarks.landmark[tip].y < landmarks.landmark[pip].y:
            count += 1
    return count >= 4

def is_fist(landmarks, image_shape):
    """Check if the hand is a fist (at least 4 fingers folded)."""
    h, w = image_shape[:2]
    tips = [4, 8, 12, 16, 20]
    pip_joints = [3, 6, 10, 14, 18]
    count = 0
    for tip, pip in zip(tips, pip_joints):
        if landmarks.landmark[tip].y > landmarks.landmark[pip].y:
            count += 1
    return count >= 4

def get_hand_center(landmarks, image_shape):
    """Return (x, y) pixel coordinates of the wrist (landmark 0)."""
    h, w = image_shape[:2]
    wrist = landmarks.landmark[0]
    return int(wrist.x * w), int(wrist.y * h)

# ------------------ SWIPE DETECTION ------------------
# We keep a short history of hand center positions.
position_history = deque(maxlen=SWIPE_FRAMES)
swipe_cooldown_counter = 0
last_gesture_name = None

def detect_swipe(landmarks, image_shape):
    """
    Detect horizontal swipe by tracking wrist movement over time.
    Returns 'swipe_left', 'swipe_right', or None.
    """
    global swipe_cooldown_counter
    center = get_hand_center(landmarks, image_shape)
    position_history.append(center)

    if swipe_cooldown_counter > 0:
        swipe_cooldown_counter -= 1
        return None

    if len(position_history) < SWIPE_FRAMES:
        return None

    xs = [p[0] for p in position_history]
    start_x = xs[0]
    end_x = xs[-1]
    dx = end_x - start_x

    if abs(dx) >= SWIPE_THRESH:
        position_history.clear()
        swipe_cooldown_counter = SWIPE_COOLDOWN
        if dx > 0:
            return "swipe_right"
        else:
            return "swipe_left"
    return None

# ------------------ MAIN LOOP ------------------
cap = cv2.VideoCapture(0)   # try 0 for default camera, change to 1 if external webcam
if not cap.isOpened():
    print("Error: Camera not found.")
    exit()

print("Starting gesture recognition. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip horizontally so it feels like a mirror
    frame = cv2.flip(frame, 1)
    landmarks = get_hand_landmarks(frame)

    current_gesture = None

    if landmarks:
        # Draw hand skeleton on the image
        mp_drawing.draw_landmarks(frame, landmarks, mp_hands.HAND_CONNECTIONS)

        # Detect swipe first
        swipe = detect_swipe(landmarks, frame.shape)
        if swipe:
            current_gesture = swipe
        elif is_open_palm(landmarks, frame.shape):
            current_gesture = "open_palm"
        elif is_fist(landmarks, frame.shape):
            current_gesture = "fist"

    # Print the detected gesture to terminal (Edge AI decision step placeholder)
    if current_gesture and current_gesture != last_gesture_name:
        print(f"Detected gesture: {current_gesture}")
        last_gesture_name = current_gesture

    # Show the gesture on screen
    if current_gesture:
        cv2.putText(frame, f"Gesture: {current_gesture}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    else:
        cv2.putText(frame, "Gesture: None", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Edge AI Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
print("System stopped.")