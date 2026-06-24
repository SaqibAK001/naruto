from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import mediapipe as mp
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


@app.get("/")
def root():

    return {
        "service": "MediaPipe Service",
        "status": "running"
    }


@app.post("/landmarks")
async def get_landmarks(
    file: UploadFile = File(...)
):

    try:

        image_bytes = await file.read()

        npimg = np.frombuffer(
            image_bytes,
            np.uint8
        )

        frame = cv2.imdecode(
            npimg,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            return {
                "detected": False,
                "error": "Invalid image"
            }

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = hands.process(rgb)

        if not result.multi_hand_landmarks:

            return {
                "detected": False
            }

        hand = result.multi_hand_landmarks[0]

        base_x = hand.landmark[0].x
        base_y = hand.landmark[0].y
        base_z = hand.landmark[0].z

        features = []

        for lm in hand.landmark:

            features.extend([
                lm.x - base_x,
                lm.y - base_y,
                lm.z - base_z
            ])
        
        print("Hand detected")

        print("Features:", len(features))

        return {
            "detected": True,
            "features": features
        }

    except Exception as e:

        print("MediaPipe Error:", e)

        return {
            "detected": False,
            "error": str(e)
        }