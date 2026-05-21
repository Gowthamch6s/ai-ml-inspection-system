import tensorflow as tf
import os

MODEL_PATH = "model/defect_detection_model.keras"
TFLITE_MODEL_PATH = "model/defect_detection_model.tflite"

model = tf.keras.models.load_model(MODEL_PATH)

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Basic optimization for smaller/faster model
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(TFLITE_MODEL_PATH, "wb") as f:
    f.write(tflite_model)

keras_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
tflite_size = os.path.getsize(TFLITE_MODEL_PATH) / (1024 * 1024)

print("TensorFlow Lite model saved successfully!")
print("Keras model size:", round(keras_size, 2), "MB")
print("TFLite model size:", round(tflite_size, 2), "MB")