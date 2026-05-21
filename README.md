# AI/ML Validation & Real-Time Inspection System

This project is a computer vision inspection system that detects casting product defects using a CNN-based image classification model. It includes model training, prediction, FastAPI deployment, confidence-based validation logic, prediction logging, monitoring metrics, and TensorFlow Lite optimization for edge deployment.

## Project Overview

The system classifies uploaded inspection images as:

- `normal`
- `defective`

Then it converts the model prediction into an inspection decision:

- `PASS` — confident normal prediction
- `FAIL` — confident defective prediction
- `REVIEW` — low-confidence prediction that should be manually checked

This makes the system more realistic for production quality inspection because uncertain predictions are not automatically accepted.

## Key Features

- CNN-based defect detection model trained on casting product images
- FastAPI REST API for image upload and inspection
- PASS / FAIL / REVIEW validation logic using confidence thresholding
- Prediction logging to CSV for auditability
- `/logs` endpoint for recent prediction history
- `/metrics` endpoint for monitoring production-style model behavior
- Drift-style warning when review rate or low-confidence rate becomes high
- TensorFlow Lite conversion for edge deployment
- Inference speed benchmarking

## Tech Stack

- Python
- TensorFlow / Keras
- TensorFlow Lite
- FastAPI
- Uvicorn
- NumPy
- Pandas
- Scikit-learn
- Pillow

## Project Structure

```text
ai_ml_inspection_system/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── dataset/
│   ├── train/
│   │   ├── normal/
│   │   └── defective/
│   │
│   └── test/
│       ├── normal/
│       └── defective/
│
├── logs/
│   ├── uploads/
│   └── prediction_log.csv
│
├── model/
│   ├── defect_detection_model.keras
│   └── defect_detection_model.tflite
│
├── train_model.py
├── predict.py
├── evaluate_model.py
├── evaluate_inspection_system.py
├── monitor_predictions.py
├── convert_to_tflite.py
├── benchmark_tflite.py
├── requirements.txt
└── README.md