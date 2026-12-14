import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Step 1: Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Training data shape:", x_train.shape)
print("Testing data shape:", x_test.shape)

# Step 2: Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Step 3: Flatten 28x28 images into 784 input features
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Step 4: Create Artificial Neural Network
model = models.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

# Step 5: Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
model.summary()

# Step 6: Train the ANN model
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.1
)

# Step 7: Evaluate the model
test_loss, test_accuracy = model.evaluate(
    x_test, y_test, verbose=0
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# Step 8: Predict handwritten digits
probabilities = model.predict(x_test[:10], verbose=0)
predicted_digits = np.argmax(probabilities, axis=1)

# Step 9: Display sample predictions
plt.figure(figsize=(12, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(
        x_test[i].reshape(28, 28),
        cmap="gray"
    )
    plt.title(
        f"Actual: {y_test[i]} | Predicted: {predicted_digits[i]}"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()
