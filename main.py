import cv2
import numpy as np
import mediapipe as mp
import pyautogui

# Setup for hand detection
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

canvas = np.zeros((480, 640, 3), dtype=np.uint8)
cap = cv2.VideoCapture(0)

drawing = False  # Drawing flag

def get_position(landmark, width, height):
    return int(landmark.x * width), int(landmark.y * height)

def get_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    h, w, _ = frame.shape

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_tip = get_position(hand_landmarks.landmark[8], w, h)
            thumb_tip = get_position(hand_landmarks.landmark[4], w, h)
            middle_tip = get_position(hand_landmarks.landmark[12], w, h)

            # Drawing with pinch gesture
            if get_distance(index_tip, thumb_tip) < 30:
                drawing = True
                cv2.circle(canvas, index_tip, 8, (0, 255, 0), -1)
            else:
                drawing = False

            # Peace sign for play/pause
            if index_tip[1] < hand_landmarks.landmark[6].y * h and middle_tip[1] < hand_landmarks.landmark[10].y * h:
                pyautogui.press("space")
                cv2.putText(frame, "Play/Pause", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    # Merge canvas and live feed
    frame = cv2.addWeighted(frame, 0.8, canvas, 0.7, 0)

    cv2.imshow("Hand Gesture Control", frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0  # Clear the canvas

cap.release()
cv2.destroyAllWindows()
