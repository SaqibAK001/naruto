from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load(
    "model.pkl"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class FeatureRequest(BaseModel):
    features: list

@app.post("/predict")
async def predict(
    request: FeatureRequest
):

    prediction = model.predict(
        [request.features]
    )[0]

    confidence = max(
        model.predict_proba(
            [request.features]
        )[0]
    )

    return {
        "sign": prediction,
        "confidence": float(confidence)
    }