import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Step 1: Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Features:")
print(iris.feature_names)

print("\nFlower Species:")
print(iris.target_names)

print("\nDataset Shape:", X.shape)

# Step 2: Split dataset into training and testing data
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 3: Normalize input features
scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Step 4: Perform one-hot encoding
y_train_encoded = tf.keras.utils.to_categorical(
    y_train,
    num_classes=3
)

y_test_encoded = tf.keras.utils.to_categorical(
    y_test,
    num_classes=3
)

# Step 5: Create ANN model
model = models.Sequential([
    layers.Input(shape=(4,)),
    layers.Dense(16, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(3, activation="softmax")
])

# Step 6: Compile the model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Step 7: Train the ANN model
history = model.fit(
    x_train,
    y_train_encoded,
    epochs=100,
    batch_size=8,
    validation_split=0.2
)

# Step 8: Evaluate the model
test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test_encoded,
    verbose=0
)

print("\nModel Evaluation Results")
print("------------------------")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# Step 9: Predict flower species
predictions = model.predict(x_test, verbose=0)

predicted_classes = np.argmax(predictions, axis=1)

# Step 10: Display classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    predicted_classes,
    target_names=iris.target_names,
    zero_division=0
))

# Step 11: Predict a new flower
new_flower = np.array([
    [5.1, 3.5, 1.4, 0.2]
])

new_flower = scaler.transform(new_flower)

new_prediction = model.predict(
    new_flower,
    verbose=0
)

predicted_species = np.argmax(new_prediction, axis=1)

print("\nNew Flower Prediction:")
print("Predicted Species:",
      iris.target_names[predicted_species[0]])
