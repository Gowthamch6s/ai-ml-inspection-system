import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory
import numpy as np

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CONFIDENCE_THRESHOLD = 0.85

test_data = image_dataset_from_directory(
    "dataset/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("Class names:", test_data.class_names)
print("0 =", test_data.class_names[0])
print("1 =", test_data.class_names[1])

model = tf.keras.models.load_model("model/defect_detection_model.keras")

y_true = np.concatenate([y.numpy() for x, y in test_data]).astype(int).flatten()
y_scores = model.predict(test_data).flatten()

total = len(y_true)

pass_count = 0
fail_count = 0
review_count = 0
correct_auto_decisions = 0
wrong_auto_decisions = 0

dangerous_passes = 0  # defective predicted as normal/pass

for true_label, score in zip(y_true, y_scores):
    # class order:
    # 0 = defective
    # 1 = normal

    if score >= 0.5:
        predicted_label = 1
        confidence = score
    else:
        predicted_label = 0
        confidence = 1 - score

    if confidence < CONFIDENCE_THRESHOLD:
        decision = "REVIEW"
        review_count += 1
    elif predicted_label == 1:
        decision = "PASS"
        pass_count += 1
    else:
        decision = "FAIL"
        fail_count += 1

    if decision != "REVIEW":
        if predicted_label == true_label:
            correct_auto_decisions += 1
        else:
            wrong_auto_decisions += 1

        if true_label == 0 and predicted_label == 1:
            dangerous_passes += 1

auto_decisions = correct_auto_decisions + wrong_auto_decisions

print("\nInspection System Results")
print("-------------------------")
print("Total images:", total)
print("PASS decisions:", pass_count)
print("FAIL decisions:", fail_count)
print("REVIEW decisions:", review_count)

print("\nAutomatic decisions:", auto_decisions)

if auto_decisions > 0:
    auto_accuracy = correct_auto_decisions / auto_decisions
    print("Automatic decision accuracy:", round(auto_accuracy * 100, 2), "%")

print("Correct automatic decisions:", correct_auto_decisions)
print("Wrong automatic decisions:", wrong_auto_decisions)
print("Dangerous passes:", dangerous_passes)

review_rate = review_count / total
print("Review rate:", round(review_rate * 100, 2), "%")