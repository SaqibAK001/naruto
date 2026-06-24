import os
import random
import requests

url = "http://127.0.0.1:8000/predict"

folder = "../../dataset/train/snake"

image_name = random.choice(
    os.listdir(folder)
)

image_path = os.path.join(
    folder,
    image_name
)

with open(image_path, "rb") as file:

    response = requests.post(
        url,
        files={"file": file}
    )

print("Image:", image_name)
print(response.json())