import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from tensorflow.keras.datasets import mnist
from sklearn.metrics import confusion_matrix, classification_report


# ============================================================
# 1. Load MNIST test dataset
# ============================================================

print("Loading MNIST test dataset...")

(_, _), (x_test, y_test) = mnist.load_data()


# ============================================================
# 2. Preprocess test images
# ============================================================

x_test = x_test.astype("float32") / 255.0

x_test = np.expand_dims(x_test, axis=-1)


# ============================================================
# 3. Load trained CNN model
# ============================================================

print("Loading trained model...")

model = tf.keras.models.load_model(
    "models/handwritten_digit_cnn.keras"
)


# ============================================================
# 4. Make predictions
# ============================================================

print("Generating predictions...")

predictions = model.predict(
    x_test,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)


# ============================================================
# 5. Generate confusion matrix
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# 6. Display confusion matrix
# ============================================================

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=range(10),
    yticklabels=range(10)
)

plt.title("Confusion Matrix - Handwritten Digit Recognition")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 7. Classification Report
# ============================================================

print("\n====================================")
print("CLASSIFICATION REPORT")
print("====================================")

print(
    classification_report(
        y_test,
        y_pred
    )
)

print("====================================")
print("Evaluation completed successfully!")
print("Confusion matrix saved in results folder.")