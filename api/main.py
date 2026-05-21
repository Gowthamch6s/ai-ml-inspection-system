import pandas as pd
import os
import shutil
import uuid
import csv
from datetime import datetime

import numpy as np
import tensorflow as tf

from fastapi import FastAPI, UploadFile, File
from tensorflow.keras.utils import load_img, img_to_array

app = FastAPI(title="AI/ML Defect Inspection API")

MODEL_PATH = "model/defect_detection_model.keras"
CONFIDENCE_THRESHOLD = 0.85
UPLOAD_FOLDER = "logs/uploads"
LOG_FILE = "logs/prediction_log.csv"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("logs", exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    raw_score = model.predict(img_array)[0][0]

    # Class order:
    # 0 = defective
    # 1 = normal
    if raw_score >= 0.5:
        label = "normal"
        confidence = float(raw_score)
    else:
        label = "defective"
        confidence = float(1 - raw_score)

    if confidence < CONFIDENCE_THRESHOLD:
        result = "REVIEW"
    elif label == "normal":
        result = "PASS"
    else:
        result = "FAIL"

    return {
        "prediction": label,
        "confidence": round(confidence * 100, 2),
        "inspection_result": result,
        "raw_score": float(raw_score)
    }


def log_prediction(original_filename, saved_filename, prediction_data):
    file_exists = os.path.isfile(LOG_FILE)

    with open(LOG_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "original_filename",
                "saved_filename",
                "prediction",
                "confidence",
                "inspection_result",
                "raw_score"
            ])

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            original_filename,
            saved_filename,
            prediction_data["prediction"],
            prediction_data["confidence"],
            prediction_data["inspection_result"],
            prediction_data["raw_score"]
        ])


@app.get("/")
def home():
    return {
        "message": "AI/ML Defect Inspection API is running"
    }


@app.post("/inspect")
async def inspect_image(file: UploadFile = File(...)):
    file_extension = file.filename.split(".")[-1]
    unique_filename = f"{uuid.uuid4()}.{file_extension}"
    file_path = os.path.join(UPLOAD_FOLDER, unique_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    prediction = predict_image(file_path)

    log_prediction(
        original_filename=file.filename,
        saved_filename=unique_filename,
        prediction_data=prediction
    )

    return {
        "filename": file.filename,
        "saved_as": unique_filename,
        **prediction
    }


@app.get("/logs")
def get_logs():
    if not os.path.exists(LOG_FILE):
        return {
            "message": "No predictions logged yet."
        }

    rows = []

    with open(LOG_FILE, mode="r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(row)

    return {
        "total_predictions": len(rows),
        "logs": rows[-20:]
    }
@app.get("/metrics")
def get_metrics():
    if not os.path.exists(LOG_FILE):
        return {
            "message": "No prediction log found yet."
        }

    df = pd.read_csv(LOG_FILE)

    if len(df) == 0:
        return {
            "message": "Prediction log is empty."
        }

    total = len(df)

    pass_count = (df["inspection_result"] == "PASS").sum()
    fail_count = (df["inspection_result"] == "FAIL").sum()
    review_count = (df["inspection_result"] == "REVIEW").sum()

    avg_confidence = df["confidence"].mean()
    low_confidence_rate = (df["confidence"] < 85).mean() * 100

    pass_rate = pass_count / total * 100
    fail_rate = fail_count / total * 100
    review_rate = review_count / total * 100

    if review_rate > 40:
        warning = "Review rate is high. Model may be uncertain on recent images."
    elif avg_confidence < 85:
        warning = "Average confidence is below expected threshold."
    else:
        warning = "System appears stable based on recent prediction logs."

    return {
        "total_predictions": int(total),
        "average_confidence": round(float(avg_confidence), 2),
        "pass_count": int(pass_count),
        "fail_count": int(fail_count),
        "review_count": int(review_count),
        "pass_rate": round(float(pass_rate), 2),
        "fail_rate": round(float(fail_rate), 2),
        "review_rate": round(float(review_rate), 2),
        "low_confidence_rate": round(float(low_confidence_rate), 2),
        "warning": warning
    }
    