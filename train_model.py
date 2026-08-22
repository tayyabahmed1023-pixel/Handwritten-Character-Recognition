import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist


# ============================================================
# 1. Create required folders
# ============================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ============================================================
# 2. Load MNIST Dataset
# ============================================================

print("\nLoading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training images:", x_train.shape)
print("Testing images :", x_test.shape)


# ============================================================
# 3. Preprocess the images
# ============================================================

# Normalize pixel values from 0-255 to 0-1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension
# (60000, 28, 28) -> (60000, 28, 28, 1)
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)


# ============================================================
# 4. Build CNN Model
# ============================================================

print("\nBuilding CNN model...")

model = models.Sequential([
    
    # First Convolutional Layer
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(28, 28, 1)
    ),
    
    layers.MaxPooling2D((2, 2)),

    # Second Convolutional Layer
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    # Third Convolutional Layer
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    # Convert feature maps into a vector
    layers.Flatten(),

    # Fully connected layer
    layers.Dense(64, activation="relu"),

    # Output layer - 10 digits
    layers.Dense(10, activation="softmax")
])


# ============================================================
# 5. Display Model Architecture
# ============================================================

model.summary()


# ============================================================
# 6. Compile the model
# ============================================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# 7. Train the CNN
# ============================================================

print("\nStarting CNN training...\n")

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)


# ============================================================
# 8. Evaluate the model
# ============================================================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\n====================================")
print("MODEL PERFORMANCE")
print("====================================")
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")
print("====================================")


# ============================================================
# 9. Save the trained model
# ============================================================

model_path = "models/handwritten_digit_cnn.keras"

model.save(model_path)

print(f"\nModel saved successfully at: {model_path}")


# ============================================================
# 10. Plot Training and Validation Accuracy
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    "results/accuracy_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 11. Plot Training and Validation Loss
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(
    "results/loss_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\nTraining completed successfully!")
print("Check the 'models' and 'results' folders.")