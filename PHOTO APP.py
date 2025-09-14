import cv2
import mediapipe as mp
import time
import numpy as np
from datetime import datetime


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils


last_gesture_time = 0
debounce_delay = 1 


filters = ['none', 'grayscale', 'sepia', 'negative', 'blur']
current_filter_index = 0

# Helper functions
def apply_filter(image, filter_type):
    if filter_type == 'grayscale':
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif filter_type == 'sepia':
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        return cv2.transform(image, kernel)
    elif filter_type == 'negative':
        return cv2.bitwise_not(image)
    elif filter_type == 'blur':
        return cv2.GaussianBlur(image, (15, 15), 0)
    return image

def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def save_photo(image):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"photo_{timestamp}.png"
    cv2.imwrite(filename, image)
    print(f" Photo saved as {filename}")

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    gesture_detected = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h, w, _ = frame.shape
            landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            ring_tip = landmarks[16]
            pinky_tip = landmarks[20]

            if distance(thumb_tip, index_tip) < 40:
                gesture_detected = 'capture'
            elif distance(thumb_tip, middle_tip) < 40:
                gesture_detected = 'filter_next'
            elif distance(thumb_tip, ring_tip) < 40:
                gesture_detected = 'filter_prev'
            elif distance(thumb_tip, pinky_tip) < 40:
                gesture_detected = 'none'

    current_time = time.time()
    if gesture_detected and current_time - last_gesture_time > debounce_delay:
        last_gesture_time = current_time

        if gesture_detected == 'capture':
            filtered = apply_filter(frame.copy(), filters[current_filter_index])
            save_photo(filtered)
        elif gesture_detected == 'filter_next':
            current_filter_index = (current_filter_index + 1) % len(filters)
        elif gesture_detected == 'filter_prev':
            current_filter_index = (current_filter_index - 1) % len(filters)

    filtered_frame = apply_filter(frame.copy(), filters[current_filter_index])
    if filters[current_filter_index] != 'none' and len(filtered_frame.shape) == 2:
        filtered_frame = cv2.cvtColor(filtered_frame, cv2.COLOR_GRAY2BGR)

    cv2.putText(filtered_frame, f"Filter: {filters[current_filter_index]}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Gesture-Controlled Photo App", filtered_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
