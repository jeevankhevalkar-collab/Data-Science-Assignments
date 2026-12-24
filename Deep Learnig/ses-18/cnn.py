import numpy as np  # noqa: I001
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf  # noqa: F401
from tensorflow import keras # type: ignore
from numpy.lib.stride_tricks import sliding_window_view

# =====================================================
# QUESTION 1: MNIST + DENSE MODEL + SHIFTED ACCURACY
# =====================================================

keras.utils.set_random_seed(42)

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Keep first 10,000 training and 2,000 test images
x_train = x_train[:10000].astype("float32") / 255.0
y_train = y_train[:10000]

x_test = x_test[:2000].astype("float32") / 255.0
y_test = y_test[:2000]

# Flatten images for Dense network
x_train_flat = x_train.reshape(-1, 784)
x_test_flat = x_test.reshape(-1, 784)

# Build Dense 784-64-10 model
model = keras.Sequential([
    keras.layers.Input(shape=(784,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    x_train_flat,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1
)

# Original test accuracy
original_loss, original_accuracy = model.evaluate(
    x_test_flat, y_test, verbose=0
)

# Shift every test image 3 pixels right
x_test_shifted = np.roll(x_test, shift=3, axis=2)

x_test_shifted_flat = x_test_shifted.reshape(-1, 784)

# Shifted test accuracy
shifted_loss, shifted_accuracy = model.evaluate(
    x_test_shifted_flat, y_test, verbose=0
)

print("Original Test Accuracy:", original_accuracy)
print("Shifted Test Accuracy:", shifted_accuracy)


# =====================================================
# QUESTION 2: PARAMETER COMPARISON TABLE
# =====================================================

# Dense parameters = (input features * outputs) + biases
# Conv parameters = (kernel height * kernel width * channels * filters) + biases

# 28x28 grayscale image
dense_28_formula = (28 * 28 * 1 * 64) + 64

# Confirm using count_params()
dense_model = keras.Sequential([
    keras.layers.Input(shape=(28 * 28 * 1,)),
    keras.layers.Dense(64)
])

dense_28_count = dense_model.count_params()

# 224x224 RGB image
dense_224_formula = (224 * 224 * 3 * 64) + 64

# Convolution parameters
conv_28 = (3 * 3 * 1 * 8) + 8
conv_224 = (3 * 3 * 3 * 8) + 8

param_data = {
    "Image": [
        "28x28 Grayscale",
        "28x28 Grayscale",
        "224x224 RGB",
        "224x224 RGB"
    ],
    "Layer": [
        "Dense (64 outputs)",
        "Conv (8 filters, 3x3)",
        "Dense (64 outputs)",
        "Conv (8 filters, 3x3)"
    ],
    "Parameters": [
        dense_28_formula,
        conv_28,
        dense_224_formula,
        conv_224
    ]
}

param_df = pd.DataFrame(param_data)

print("\nParameter Comparison:")
print(param_df)

print("\n28x28 Dense Formula Count:", dense_28_formula)
print("28x28 Dense count_params():", dense_28_count)

assert dense_28_formula == dense_28_count

param_df.to_csv("param_table.csv", index=False)


# =====================================================
# QUESTION 3: EDGE FEATURE MAPS FOR DIGITS 1, 4, 7
# =====================================================

# Vertical-edge kernel
kernel = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

def create_edge_map(image):
    windows = sliding_window_view(image, (3, 3))
    feature_map = np.sum(windows * kernel, axis=(-1, -2))
    return feature_map

digits = [1, 4, 7]

fig, axes = plt.subplots(3, 2, figsize=(8, 12))

for row, digit in enumerate(digits):

    # Find first test image of the required digit
    index = np.where(y_test == digit)[0][0]

    image = x_test[index]

    # Calculate edge feature map
    feature_map = create_edge_map(image)

    # Original digit
    axes[row, 0].imshow(image, cmap="gray")
    axes[row, 0].set_title(f"Original Digit: {digit}")
    axes[row, 0].axis("off")

    # Edge feature map
    axes[row, 1].imshow(feature_map, cmap="gray")
    axes[row, 1].set_title(f"Vertical Edge Map: {digit}")
    axes[row, 1].axis("off")

plt.tight_layout()
plt.savefig("digit_feature_maps.png", dpi=300)
plt.show()


# =====================================================
# QUESTION 4: TRANSLATION INVARIANCE
# =====================================================

raw_pixel_changes = []
edge_max_changes = []

# Measure on 200 test images
for i in range(200):

    original_image = x_test[i]

    # Shift image 3 pixels right
    shifted_image = np.roll(original_image, shift=3, axis=1)

    # Mean absolute change in raw pixels
    raw_change = np.mean(
        np.abs(original_image - shifted_image)
    )

    raw_pixel_changes.append(raw_change)

    # Original edge feature map
    original_edge = create_edge_map(original_image)

    # Shifted edge feature map
    shifted_edge = create_edge_map(shifted_image)

    # Absolute change in maximum edge value
    edge_change = abs(
        np.max(original_edge) - np.max(shifted_edge)
    )

    edge_max_changes.append(edge_change)

# Calculate average changes
average_raw_change = np.mean(raw_pixel_changes)
average_edge_change = np.mean(edge_max_changes)

print("\nTranslation Sensitivity Results:")
print("Average Raw Pixel Change:", average_raw_change)
print("Average Edge Maximum Change:", average_edge_change)

# Save results
sensitivity_df = pd.DataFrame({
    "Measurement": [
        "Mean Absolute Raw Pixel Change",
        "Mean Absolute Edge Maximum Change"
    ],
    "Average Change": [
        average_raw_change,
        average_edge_change
    ]
})

sensitivity_df.to_csv("shift_sensitivity.csv", index=False)

