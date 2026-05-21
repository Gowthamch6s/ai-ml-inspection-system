import sys
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np

CONFIDENCE_THRESHOLD = 0.85

# Check if user gave an image path
if len(sys.argv) < 2:
    print("Usage:")
    print("python predict.py path/to/image.jpeg")
    sys.exit()

image_path = sys.argv[1]

# Load trained model
model = tf.keras.models.load_model("model/defect_detection_model.keras")

# Load image
img = load_img(image_path, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

# Predict
raw_score = model.predict(img_array)[0][0]

# Class order:
# 0 = defective
# 1 = normal
if raw_score >= 0.5:
    label = "normal"
    confidence = raw_score
else:
    label = "defective"
    confidence = 1 - raw_score

# Inspection decision
if confidence < CONFIDENCE_THRESHOLD:
    result = "REVIEW"
elif label == "normal":
    result = "PASS"
else:
    result = "FAIL"

print("Image:", image_path)
print("Raw model score:", float(raw_score))
print("Prediction:", label)
print("Confidence:", round(float(confidence) * 100, 2), "%")
print("Inspection Result:", result)