import cv2
import numpy as np
import mediapipe as mp
import pyautogui
import time

# Setup for hand detection
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

canvas = np.zeros((480, 640, 3), dtype=np.uint8)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

drawing = False
last_action_time = 0
cooldown = 1.0  # seconds
prev_time = 0
prev_point = None

def get_position(landmark, width, height):
    return int(landmark.x * width), int(landmark.y * height)

def get_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def fingers_up(hand_landmarks):
    tip_ids = [4, 8, 12, 16, 20]
    fingers = []

    # Thumb
    if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for id in range(1, 5):
        if hand_landmarks.landmark[tip_ids[id]].y < hand_landmarks.landmark[tip_ids[id] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

def is_fist(landmarks):
    return all([
        landmarks.landmark[8].y > landmarks.landmark[6].y,
        landmarks.landmark[12].y > landmarks.landmark[10].y,
        landmarks.landmark[16].y > landmarks.landmark[14].y,
        landmarks.landmark[20].y > landmarks.landmark[18].y
    ])

def is_thumb_up(landmarks):
    return landmarks.landmark[4].y < landmarks.landmark[3].y and landmarks.landmark[4].y < landmarks.landmark[2].y

def is_thumb_down(landmarks):
    return landmarks.landmark[4].y > landmarks.landmark[3].y and landmarks.landmark[4].y > landmarks.landmark[2].y

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    h, w, _ = frame.shape

    current_time = time.time()

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_tip = get_position(hand_landmarks.landmark[8], w, h)
            thumb_tip = get_position(hand_landmarks.landmark[4], w, h)

            fingers = fingers_up(hand_landmarks)

            # ✏️ Drawing (index + thumb close)
            if get_distance(index_tip, thumb_tip) < 30:
                drawing = True
                if prev_point is not None:
                    # Smooth line drawing in green
                    cv2.line(canvas, prev_point, index_tip, (0, 255, 0), 5)
                prev_point = index_tip
            else:
                drawing = False
                prev_point = None

            # 🖖 Play/Pause (index + middle + ring up only)
            if fingers == [0, 1, 1, 1, 0]:
                if current_time - last_action_time > cooldown:
                    pyautogui.press('space')
                    last_action_time = current_time
                    cv2.putText(frame, "Play/Pause", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            # 👉 Forward 10s (index only)
            elif fingers == [0, 1, 0, 0, 0]:
                if current_time - last_action_time > cooldown:
                    pyautogui.press('right')
                    last_action_time = current_time
                    cv2.putText(frame, "Forward 10s", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # 🤙 Rewind 10s (pinky only)
            elif fingers == [0, 0, 0, 0, 1]:
                if current_time - last_action_time > cooldown:
                    pyautogui.press('left')
                    last_action_time = current_time
                    cv2.putText(frame, "Rewind 10s", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 100, 255), 2)

            # ✋ Clear canvas (all fingers up)
            elif sum(fingers) == 5:
                canvas[:] = 0
                cv2.putText(frame, "Canvas Cleared", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            # 👍 Volume up
            elif is_thumb_up(hand_landmarks):
                if current_time - last_action_time > cooldown:
                    pyautogui.press('up')
                    last_action_time = current_time
                    cv2.putText(frame, "Volume Up", (10, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 👎 Volume down
            elif is_thumb_down(hand_landmarks):
                if current_time - last_action_time > cooldown:
                    pyautogui.press('down')
                    last_action_time = current_time
                    cv2.putText(frame, "Volume Down", (10, 260), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

            # ✊ Fullscreen toggle
            elif is_fist(hand_landmarks):
                if current_time - last_action_time > cooldown:
                    pyautogui.press('f')
                    last_action_time = current_time
                    cv2.putText(frame, "Fullscreen", (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Merge canvas and frame
    frame = cv2.addWeighted(frame, 0.9, canvas, 0.1, 0)

    # FPS display
    fps = int(1 / (time.time() - prev_time)) if time.time() != prev_time else 0
    prev_time = time.time()
    cv2.putText(frame, f'FPS: {fps}', (500, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 0), 2)

    cv2.imshow("Hand Gesture Control", frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0

cap.release()
cv2.destroyAllWindows()
