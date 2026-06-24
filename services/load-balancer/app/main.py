from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import httpx

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

workers = [
    "http://127.0.0.1:8001/predict",
    "http://127.0.0.1:8002/predict"
]

current = 0


@app.post("/classify")
async def classify(file: UploadFile = File(...)):
    global current

    worker = workers[current]
    current = (current + 1) % len(workers)

    print("Selected worker:", worker)

    content = await file.read()

    try:
        async with httpx.AsyncClient() as client:

            response = await client.post(
                worker,
                files={
                    "file": (
                        file.filename,
                        content,
                        file.content_type
                    )
                }
            )

        print("Worker status:", response.status_code)
        print("Worker response:", response.text)

        return response.json()

    except Exception as e:
        print("LOAD BALANCER ERROR:", e)

        return {
            "error": str(e)
        }