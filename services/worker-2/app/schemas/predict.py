from pydantic import BaseModel

class PredictionResponse(BaseModel):
    sign: str
    confidence: float