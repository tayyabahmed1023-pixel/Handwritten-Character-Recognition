import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image


# ============================================================
# 1. Load the trained CNN model
# ============================================================

print("Loading trained model...")

model = tf.keras.models.load_model(
    "models/handwritten_digit_cnn.keras"
)

print("Model loaded successfully!")


# ============================================================
# 2. Load your handwritten image
# ============================================================

image_path = "images/digit.jpg"

print("\nLoading image:")
print(image_path)

image = Image.open(image_path).convert("L")


# ============================================================
# 3. Resize image to 28 x 28
# ============================================================

image = image.resize((28, 28))


# ============================================================
# 4. Convert image to NumPy array
# ============================================================

image_array = np.array(image)


# ============================================================
# 5. Invert image if necessary
# ============================================================

# MNIST uses:
# Black background + White digit

if image_array.mean() > 127:
    image_array = 255 - image_array


# ============================================================
# 6. Normalize pixel values
# ============================================================

image_array = image_array.astype("float32") / 255.0


# ============================================================
# 7. Reshape image for CNN
# ============================================================

image_array = image_array.reshape(
    1,
    28,
    28,
    1
)


# ============================================================
# 8. Predict the digit
# ============================================================

prediction = model.predict(
    image_array,
    verbose=0
)

predicted_digit = np.argmax(prediction[0])

confidence = np.max(prediction[0]) * 100


# ============================================================
# 9. Display prediction in terminal
# ============================================================

print("\n====================================")
print("HANDWRITTEN DIGIT RECOGNITION")
print("====================================")

print(f"Predicted Digit : {predicted_digit}")
print(f"Confidence      : {confidence:.2f}%")

print("====================================")


# ============================================================
# 10. Display image and prediction
# ============================================================

plt.figure(figsize=(5, 5))

plt.imshow(
    image_array.reshape(28, 28),
    cmap="gray"
)

plt.title(
    f"Predicted Digit: {predicted_digit}\n"
    f"Confidence: {confidence:.2f}%"
)

plt.axis("off")

plt.show()