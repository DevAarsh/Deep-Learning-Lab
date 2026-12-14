import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Step 1: Load Breast Cancer Wisconsin dataset
dataset = load_breast_cancer()

X = dataset.data
y = dataset.target

print("Dataset Shape:", X.shape)
print("Number of Features:", X.shape[1])
print("Target Classes:", dataset.target_names)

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

# Step 4: Define different ANN configurations
configurations = [
    {
        "name": "Small Network",
        "hidden": [16],
        "dropout": 0.0,
        "learning_rate": 0.001,
        "batch_size": 32
    },
    {
        "name": "Deep Network",
        "hidden": [64, 32, 16],
        "dropout": 0.0,
        "learning_rate": 0.001,
        "batch_size": 32
    },
    {
        "name": "Deep Network with Dropout",
        "hidden": [64, 32, 16],
        "dropout": 0.3,
        "learning_rate": 0.001,
        "batch_size": 32
    },
    {
        "name": "Lower Learning Rate",
        "hidden": [64, 32],
        "dropout": 0.2,
        "learning_rate": 0.0005,
        "batch_size": 16
    }
]

# Store model results and training history
results = []
histories = {}

# Step 5: Train and evaluate different ANN models
for config in configurations:

    tf.keras.backend.clear_session()
    tf.random.set_seed(42)

    model = models.Sequential()

    model.add(layers.Input(shape=(x_train.shape[1],)))

    # Add hidden layers
    for neurons in config["hidden"]:
        model.add(
            layers.Dense(neurons, activation="relu")
        )

        if config["dropout"] > 0:
            model.add(
                layers.Dropout(config["dropout"])
            )

    # Output layer
    model.add(
        layers.Dense(1, activation="sigmoid")
    )

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config["learning_rate"]
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    print("\nTraining:", config["name"])
    model.summary()

    # Train model
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=60,
        batch_size=config["batch_size"],
        verbose=0
    )

    # Evaluate model
    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    predictions = model.predict(
        x_test,
        verbose=0
    ).ravel()

    predicted_classes = (
        predictions >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        predicted_classes
    )

    # Store results
    results.append({
        "Configuration": config["name"],
        "Test Accuracy": accuracy,
        "Test Loss": test_loss,
        "Training Accuracy": history.history["accuracy"][-1],
        "Validation Accuracy": history.history["val_accuracy"][-1]
    })

    histories[config["name"]] = history.history

# Step 6: Display comparison of ANN configurations
results_df = pd.DataFrame(results)

print("\nANN Configuration Comparison")
print("----------------------------")
print(results_df.round(4).to_string(index=False))

# Step 7: Plot training and validation accuracy
plt.figure(figsize=(10, 5))

for name, history in histories.items():
    plt.plot(
        history["accuracy"],
        label=name + " - Training"
    )

    plt.plot(
        history["val_accuracy"],
        linestyle="--",
        label=name + " - Validation"
    )

plt.title("Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 8: Plot training and validation loss
plt.figure(figsize=(10, 5))

for name, history in histories.items():
    plt.plot(
        history["loss"],
        label=name + " - Training"
    )

    plt.plot(
        history["val_loss"],
        linestyle="--",
        label=name + " - Validation"
    )

plt.title("Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nExperiment 5 Completed Successfully!")
