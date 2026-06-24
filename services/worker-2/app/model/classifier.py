import joblib
import numpy as np
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model_weights",
    "model.pkl"
)

model = joblib.load(MODEL_PATH)


def predict(features):

    x = np.array(
        features,
        dtype=np.float32
    ).reshape(1, -1)

    print(
        "INPUT FEATURE COUNT:",
        x.shape[1]
    )

    try:

        prediction = model.predict(x)[0]

        confidence = float(
            max(
                model.predict_proba(x)[0]
            )
        )

        return (
            prediction,
            round(confidence, 4)
        )

    except Exception as e:

        print(
            "CLASSIFIER ERROR:",
            str(e)
        )

        raise