import cv2
import mediapipe as mp
import numpy as np
import math
from collections import deque

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

# Object position
obj_x, obj_y = 300, 300

# Multiple trails
num_trails = 6
trails = [deque(maxlen=25) for _ in range(num_trails)]

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, c = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    pinch = False
    lm_list = []
    cx, cy = 0, 0

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            lm_list = []

            for id, lm in enumerate(handLms.landmark):
                px, py = int(lm.x * w), int(lm.y * h)
                lm_list.append((px, py))

            if len(lm_list) >= 9:
                # Thumb tip & Index tip
                x1, y1 = lm_list[4]
                x2, y2 = lm_list[8]

                cx, cy = x2, y2

                # Distance
                distance = math.hypot(x2 - x1, y2 - y1)

                # Draw connection
                cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 2)

                if distance < 40:
                    pinch = True
                    cv2.circle(img, (cx, cy), 12, (0, 255, 0), cv2.FILLED)
                else:
                    cv2.circle(img, (cx, cy), 12, (255, 0, 255), cv2.FILLED)

    # Move object + update multiple trails
    if pinch:
        obj_x, obj_y = cx, cy

        for i, trail in enumerate(trails):
            # wave offsets
            offset_x = int(10 * np.sin(i + cx * 0.05))
            offset_y = int(10 * np.cos(i + cy * 0.05))

            trail.appendleft((obj_x + offset_x, obj_y + offset_y))

    # Draw multi-wave neon trails
    for t_index, trail in enumerate(trails):
        for i in range(1, len(trail)):
            if trail[i - 1] is None or trail[i] is None:
                continue

            thickness = int(np.sqrt(len(trail) / float(i + 1)) * 3)

            # Color variation
            color = (
                (50 + t_index * 40) % 255,
                (255 - i * 10) % 255,
                (150 + t_index * 30) % 255
            )

            cv2.line(img, trail[i - 1], trail[i], color, thickness)

    # Draw floating object
    cv2.circle(img, (obj_x, obj_y), 30, (0, 255, 255), cv2.FILLED)
    cv2.circle(img, (obj_x, obj_y), 50, (0, 255, 255), 2)

    # UI text
    cv2.putText(img, "Pinch to Grab & Move (Multi-Wave)", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Anti-Gravity Multi-Wave Controller", img)

    # Exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()