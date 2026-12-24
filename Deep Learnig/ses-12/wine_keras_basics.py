
import numpy as np  # noqa: I001
import pandas as pd  # noqa: F401
import tensorflow as tf
import time
import matplotlib.pyplot as plt

from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score  # noqa: F401


# ==========================================
# TASK 1: LOAD WINE DATASET
# ==========================================

wine = load_wine()

X = wine.data
y = wine.target

print("Dataset Shape:", X.shape)
print("Target Classes:", np.unique(y))

# Split: 70 / 15 / 15
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

# Standardization: fit only on training data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("\nTrain Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Test Shape:", X_test.shape)


# ==========================================
# TASK 1: SEQUENTIAL MODEL
# ==========================================

model = keras.Sequential([
    keras.Input(shape=(13,)),
    layers.Dense(16, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(3, activation="softmax")
])

print("\nSequential Model Summary:")
model.summary()


# Calculate parameters of each layer
layer_parameters = []

inputs = 13

for units in [16, 8, 3]:

    params = inputs * units + units

    layer_parameters.append(params)

    print(
        f"Inputs: {inputs}, Units: {units}, Parameters: {params}"
    )

    inputs = units

total_parameters = sum(layer_parameters)

print("\nTotal Parameters:", total_parameters)
print("Model Parameters:", model.count_params())

assert total_parameters == 387
assert total_parameters == model.count_params()

print("Parameter count assertion passed!")


# ==========================================
# TASK 2: FUNCTIONAL API MODEL
# ==========================================

# Create Functional model
functional_input = keras.Input(shape=(13,))

x = layers.Dense(16, activation="relu")(functional_input)
x = layers.Dense(8, activation="relu")(x)

functional_output = layers.Dense(
    3,
    activation="softmax"
)(x)

functional_model = keras.Model(
    inputs=functional_input,
    outputs=functional_output
)

print("\nFunctional Model Summary:")
functional_model.summary()

# Copy Sequential weights to Functional model
functional_model.set_weights(model.get_weights())

# Predictions on test data
sequential_predictions = model.predict(
    X_test,
    verbose=0
)

functional_predictions = functional_model.predict(
    X_test,
    verbose=0
)

# Compare predictions
assert np.allclose(
    sequential_predictions,
    functional_predictions,
    atol=1e-6
)

print("\nBoth models give identical predictions!")
print("Functional API assertion passed!")


# ==========================================
# TASK 3: DEVICE REPORT
# ==========================================

devices = tf.config.list_physical_devices()

print("\nTensorFlow Version:", tf.__version__)
print("Physical Devices:", devices)

report = []

report.append("TensorFlow Device Report")
report.append("========================")
report.append(f"TensorFlow Version: {tf.__version__}")
report.append(f"Physical Devices: {devices}")


# Create 2000 x 2000 matrices
a = tf.random.normal((2000, 2000))
b = tf.random.normal((2000, 2000))


def benchmark_device(device_name):

    start = time.perf_counter()

    with tf.device(device_name):

        for _ in range(10):
            result = tf.matmul(a, b)

            # Ensure operation completes before timing ends
            _ = result.numpy()

    end = time.perf_counter()

    elapsed = end - start

    message = (
        f"{device_name} - 10 matmul calls: "
        f"{elapsed:.4f} seconds"
    )

    print(message)
    report.append(message)


# CPU timing
benchmark_device("/CPU:0")


# GPU timing only if available
gpu_devices = tf.config.list_physical_devices("GPU")

if gpu_devices:

    benchmark_device("/GPU:0")

else:

    message = "GPU not detected. GPU benchmark skipped."
    print(message)
    report.append(message)


# Save device report
with open("device_report.txt", "w") as file:

    file.write("\n".join(report))

print("\nDevice report saved!")


# ==========================================
# TASK 4: COMPILE AND TRAIN MODEL
# ==========================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=40,
    batch_size=16,
    validation_data=(X_val, y_val),
    verbose=1
)


# ==========================================
# TEST ACCURACY
# ==========================================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# ==========================================
# LOSS CURVES
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Wine Classification Loss Curves")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig("wine_curves.png")
plt.show()


print("\nAll tasks completed successfully!")
