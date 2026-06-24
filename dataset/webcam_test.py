import cv2
import joblib
import mediapipe as mp
import time
import requests

from collections import deque, Counter

# =========================
# LOAD MODEL
# =========================

model = joblib.load(
    "../services/worker-1/model_weights/model.pkl"
)

# =========================
# JUTSU SERVICE
# =========================

JUTSU_URL = "http://127.0.0.1:8004/sign"

# =========================
# MEDIAPIPE
# =========================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =========================
# CAMERA
# =========================

cap = cv2.VideoCapture(0)

print("Camera opened:", cap.isOpened())

# =========================
# SMOOTHING
# =========================

prediction_buffer = deque(maxlen=10)

last_sent_sign = None
stable_frames = 0

# =========================
# JUTSU DISPLAY
# =========================

current_jutsu = ""

current_image = None

jutsu_time = 0

# =========================
# FPS
# =========================

prev_time = time.time()

# =========================
# MAIN LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        hand = result.multi_hand_landmarks[0]

        features = []

        base_x = hand.landmark[0].x
        base_y = hand.landmark[0].y
        base_z = hand.landmark[0].z

        for lm in hand.landmark:

            features.extend([
                lm.x - base_x,
                lm.y - base_y,
                lm.z - base_z
            ])

        prediction = model.predict(
            [features]
        )[0]

        confidence = max(
            model.predict_proba(
                [features]
            )[0]
        )

        prediction_buffer.append(
            prediction
        )

        smoothed_prediction = Counter(
            prediction_buffer
        ).most_common(1)[0][0]

        # =========================
        # STABILITY CHECK
        # =========================

        if smoothed_prediction == last_sent_sign:
            stable_frames += 1
        else:
            stable_frames = 0

        if stable_frames >= 20:

            stable_frames = 0

            try:
                print("Sending:", smoothed_prediction)

                response = requests.post(
                    JUTSU_URL,
                    json={
                        "sign": smoothed_prediction
                    },
                    timeout=1
                )

                print(response.status_code)
                print(response.text)

                data = response.json()

                print(
                    "Sent:",
                    smoothed_prediction,
                    "| Response:",
                    data
                )

                if data.get("detected"):

                    current_jutsu = data["jutsu"]["name"]
                    jutsu_time = time.time()

                    image_path = data["jutsu"]["animation_url"]

                    current_image = cv2.imread(image_path)

                    print("Loaded image:", image_path)

            except Exception as e:

                print(
                    "Jutsu Service Error:",
                    e
                )

        last_sent_sign = smoothed_prediction

        # =========================
        # DRAW LANDMARKS
        # =========================

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        # =========================
        # DRAW SIGN
        # =========================

        cv2.putText(
            frame,
            f"Sign: {smoothed_prediction}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Conf: {confidence:.2f}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # =========================
        # SHOW JUTSU
        # =========================

        if (
            current_jutsu != ""
            and
            time.time() - jutsu_time < 5
        ):

            cv2.putText(
                frame,
                f"JUTSU: {current_jutsu}",
                (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            if current_image is not None:

                try:

                    resized = cv2.resize(
                        current_image,
                        (250, 250)
                    )

                    h, w = frame.shape[:2]

                    frame[
                        20:270,
                        w - 270:w - 20
                    ] = resized

                except Exception as e:

                    print(
                        "Image Display Error:",
                        e
                    )

    # =========================
    # FPS
    # =========================

    current_time = time.time()

    fps = 1 / (
        current_time - prev_time
    )

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # =========================
    # SHOW WINDOW
    # =========================

    cv2.imshow(
        "Naruto Jutsu Tester",
        frame
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break

# =========================
# CLEANUP
# =========================

cap.release()
hands.close()
cv2.destroyAllWindows()