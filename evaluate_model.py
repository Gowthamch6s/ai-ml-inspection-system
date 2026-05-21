import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

test_data = image_dataset_from_directory(
    "dataset/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("Class names:", test_data.class_names)
print("Class mapping:")
print("0 =", test_data.class_names[0])
print("1 =", test_data.class_names[1])

model = tf.keras.models.load_model("model/defect_detection_model.keras")

y_true = np.concatenate([y.numpy() for x, y in test_data]).astype(int).flatten()

y_scores = model.predict(test_data).flatten()

y_pred = (y_scores >= 0.5).astype(int)

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=test_data.class_names))