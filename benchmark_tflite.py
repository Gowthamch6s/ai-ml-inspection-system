import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array

TFLITE_MODEL_PATH = "model/defect_detection_model.tflite"
IMAGE_PATH = "dataset/test/normal/cast_ok_0_9393.jpeg"
NUM_RUNS = 50

# Load and prepare image
img = load_img(IMAGE_PATH, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0).astype(np.float32)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Warm-up run
interpreter.set_tensor(input_details[0]["index"], img_array)
interpreter.invoke()
interpreter.get_tensor(output_details[0]["index"])

times = []

for _ in range(NUM_RUNS):
    start_time = time.time()

    interpreter.set_tensor(input_details[0]["index"], img_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])

    end_time = time.time()
    times.append((end_time - start_time) * 1000)

avg_time = sum(times) / len(times)
min_time = min(times)
max_time = max(times)

raw_score = output[0][0]

if raw_score >= 0.5:
    label = "normal"
    confidence = raw_score
else:
    label = "defective"
    confidence = 1 - raw_score

print("TFLite Benchmark Results")
print("------------------------")
print("Image:", IMAGE_PATH)
print("Prediction:", label)
print("Confidence:", round(float(confidence) * 100, 2), "%")
print("Average inference time:", round(avg_time, 2), "ms")
print("Fastest inference time:", round(min_time, 2), "ms")
print("Slowest inference time:", round(max_time, 2), "ms")
print("Model file:", TFLITE_MODEL_PATH)