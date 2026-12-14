import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

import urllib.request
import zipfile
import io

# Set random seed
np.random.seed(42)
tf.random.set_seed(42)

# Step 1: Download SMS Spam Collection dataset
url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

with urllib.request.urlopen(url) as response:
    dataset_zip = response.read()

with zipfile.ZipFile(io.BytesIO(dataset_zip)) as archive:
    with archive.open("SMSSpamCollection") as file:
        df = pd.read_csv(
            file,
            sep="\t",
            header=None,
            names=["label", "message"]
        )

# Step 2: Display dataset information
print("Dataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)

# Step 3: Convert labels into numerical values
# Ham = 0, Spam = 1
df["target"] = (df["label"] == "spam").astype(int)

texts = df["message"].astype(str).values
labels = df["target"].values

# Step 4: Split dataset into training and testing data
x_train, x_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# Step 5: Convert text into numerical sequences
vectorizer = layers.TextVectorization(
    max_tokens=10000,
    output_mode="int",
    output_sequence_length=100
)

vectorizer.adapt(
    tf.data.Dataset.from_tensor_slices(x_train).batch(32)
)

# Step 6: Create ANN model
model = models.Sequential([
    layers.Input(shape=(), dtype=tf.string),
    vectorizer,
    layers.Embedding(
        input_dim=10000,
        output_dim=32,
        mask_zero=True
    ),
    layers.GlobalAveragePooling1D(),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

# Step 7: Compile the model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Step 8: Train the model
history = model.fit(
    x_train,
    y_train,
    validation_split=0.2,
    epochs=8,
    batch_size=32
)

# Step 9: Evaluate model
probabilities = model.predict(x_test, verbose=0).ravel()

predictions = (probabilities >= 0.5).astype(int)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, zero_division=0
)
recall = recall_score(
    y_test, predictions, zero_division=0
)

print("\nModel Evaluation")
print("----------------")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Ham", "Spam"],
    zero_division=0
))

# Step 10: Test a sample message
sample_message = np.array([
    "Congratulations! You have won a free prize. Call now!"
])

sample_probability = model.predict(
    sample_message,
    verbose=0
)[0][0]

if sample_probability >= 0.5:
    print("\nSample Prediction: SPAM")
else:
    print("\nSample Prediction: NOT SPAM")

print("Spam Probability:", sample_probability)
