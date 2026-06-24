from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import cv2
import numpy as np

from app.cv.mediapipe_detector import extract_landmarks
from app.model.classifier import predict

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
async def classify(
    file: UploadFile = File(...)
):
    image_bytes = await file.read()

    np_arr = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        np_arr,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return JSONResponse(
            status_code=400,
            content={
                "sign": None,
                "confidence": 0,
                "message": "Could not decode image"
            }
        )

    result = extract_landmarks(image)

    if result is None:
        return JSONResponse(
            status_code=400,
            content={
                "sign": None,
                "confidence": 0,
                "message": "No hand detected"
            }
        )

    features = result["features"]

    hand_x = result["x"]
    hand_y = result["y"]

    sign, confidence = predict(features)

    return {
        "sign": sign,
        "confidence": confidence,
        "hand_x": hand_x,
        "hand_y": hand_y
    }