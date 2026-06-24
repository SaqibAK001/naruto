from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.jutsu_engine import JutsuEngine

app = FastAPI()

engine = JutsuEngine()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SignRequest(BaseModel):
    sign: str


@app.post("/sign")
async def receive_sign(sign_request: SignRequest):

    print("Current Sign:", sign_request.sign)

    result = engine.add_sign(
        sign_request.sign
    )

    return result