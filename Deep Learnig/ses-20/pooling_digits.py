import numpy as np  # noqa: I001 # type: ignore
import pandas as pd  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
import time

from scipy.signal import correlate2d  # type: ignore
from sklearn.datasets import load_digits  # type: ignore
from sklearn.model_selection import train_test_split  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore
from sklearn.linear_model import LogisticRegression  # type: ignore
from sklearn.metrics import accuracy_score  # type: ignore

# =====================================================
# QUESTION 1: LOAD DIGITS DATA + POOL2D FUNCTION
# =====================================================

digits = load_digits()

X = digits.images.astype("float32") / 16.0
y = digits.target

print("Images Shape:", X.shape)
print("Labels Shape:", y.shape)


def pool2d(img, size=2, stride=2, mode="max"):

    img = np.asarray(img, dtype=float)

    if img.ndim != 2:
        raise ValueError("Image must be 2D.")

    if size <= 0 or stride <= 0:
        raise ValueError("Size and stride must be positive.")

    if mode not in ["max", "avg"]:
        raise ValueError("Mode must be 'max' or 'avg'.")

    h, w = img.shape

    out_h = (h - size) // stride + 1
    out_w = (w - size) // stride + 1

    if out_h <= 0 or out_w <= 0:
        raise ValueError("Pooling window is larger than image.")

    output = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            row = i * stride
            col = j * stride

            patch = img[row : row + size, col : col + size]

            if mode == "max":
                output[i, j] = np.max(patch)

            else:
                output[i, j] = np.mean(patch)

    return output


# Hand-made 4x4 matrix
test_matrix = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])

expected_max = np.array([[6, 8], [14, 16]])

expected_avg = np.array([[3.5, 5.5], [11.5, 13.5]])

max_result = pool2d(test_matrix, mode="max")
avg_result = pool2d(test_matrix, mode="avg")

assert np.allclose(max_result, expected_max)
assert np.allclose(avg_result, expected_avg)

print("\nMax Pooling Result:")
print(max_result)

print("\nAverage Pooling Result:")
print(avg_result)

print("Pooling hand calculation tests passed!")


# =====================================================
# QUESTION 2: SOBEL FEATURES + THREE POOLING METHODS
# =====================================================

vertical_sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])

horizontal_sobel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])


def extract_features(images, pooling="none"):

    feature_list = []

    for img in images:
        # Vertical edge detection
        vertical = correlate2d(img, vertical_sobel, mode="same")

        # Horizontal edge detection
        horizontal = correlate2d(img, horizontal_sobel, mode="same")

        # ReLU
        vertical = np.maximum(0, vertical)
        horizontal = np.maximum(0, horizontal)

        # Pooling
        if pooling == "max":
            vertical = pool2d(vertical, size=2, stride=2, mode="max")

            horizontal = pool2d(horizontal, size=2, stride=2, mode="max")

        elif pooling == "avg":
            vertical = pool2d(vertical, size=2, stride=2, mode="avg")

            horizontal = pool2d(horizontal, size=2, stride=2, mode="avg")

        # Combine both edge maps
        combined = np.concatenate([vertical.flatten(), horizontal.flatten()])

        feature_list.append(combined)

    return np.array(feature_list)


# Create three feature sets
X_none = extract_features(X, pooling="none")
X_max = extract_features(X, pooling="max")
X_avg = extract_features(X, pooling="avg")

print("\nFeature Counts:")
print("No Pooling:", X_none.shape[1])
print("Max Pooling:", X_max.shape[1])
print("Average Pooling:", X_avg.shape[1])

# Verify feature counts
assert X_none.shape[1] == 128
assert X_max.shape[1] == 32
assert X_avg.shape[1] == 32

print("Feature count assertions passed!")


# =====================================================
# QUESTION 3: TRAIN TEST SPLIT + LOGISTIC REGRESSION
# =====================================================

X_train_none, X_test_none, y_train, y_test = train_test_split(
    X_none, y, test_size=0.30, stratify=y, random_state=42
)

X_train_max, X_test_max, _, _ = train_test_split(
    X_max, y, test_size=0.30, stratify=y, random_state=42
)

X_train_avg, X_test_avg, _, _ = train_test_split(
    X_avg, y, test_size=0.30, stratify=y, random_state=42
)


feature_sets = {
    "No Pooling": (X_train_none, X_test_none),
    "Max Pooling": (X_train_max, X_test_max),
    "Average Pooling": (X_train_avg, X_test_avg),
}

trained_models = {}
scalers = {}
results = []

for name, (X_train, X_test) in feature_sets.items():
    # Fit scaler only on training data
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression
    model = LogisticRegression(max_iter=2000)

    start_time = time.time()

    model.fit(X_train_scaled, y_train)

    training_seconds = time.time() - start_time

    # Test accuracy
    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)

    trained_models[name] = model
    scalers[name] = scaler

    results.append(
        {
            "Pooling": name,
            "Feature Count": X_train.shape[1],
            "Test Accuracy": accuracy,
            "Training Seconds": training_seconds,
        }
    )

    print(f"\n{name}")
    print("Test Accuracy:", accuracy)
    print("Training Seconds:", training_seconds)


# Save pooling results
results_df = pd.DataFrame(results)

results_df.to_csv("pooling_results.csv", index=False)

print("\nPooling Results:")
print(results_df)


# =====================================================
# QUESTION 4: SHIFT TEST IMAGES + ACCURACY DROP
# =====================================================

# Shift all test digits one pixel right
X_shifted = np.roll(X, shift=1, axis=2)

# Recompute shifted features
X_shifted_none = extract_features(X_shifted, pooling="none")

X_shifted_max = extract_features(X_shifted, pooling="max")

X_shifted_avg = extract_features(X_shifted, pooling="avg")

shifted_feature_sets = {
    "No Pooling": X_shifted_none,
    "Max Pooling": X_shifted_max,
    "Average Pooling": X_shifted_avg,
}

original_accuracies = {}
shifted_accuracies = {}

for name, (X_train, X_test) in feature_sets.items():
    scaler = scalers[name]
    model = trained_models[name]

    # Original accuracy
    X_test_scaled = scaler.transform(X_test)

    original_predictions = model.predict(X_test_scaled)

    original_accuracy = accuracy_score(y_test, original_predictions)

    # Shifted test indices
    shifted_test = shifted_feature_sets[name][
        np.where(np.isin(np.arange(len(y)), np.where(np.ones(len(y), dtype=bool))[0]))[
            0
        ]
    ]

    # Use exactly the same test indices as the original split
    _, test_indices = train_test_split(
        np.arange(len(y)), test_size=0.30, stratify=y, random_state=42
    )

    shifted_test = shifted_feature_sets[name][test_indices]

    shifted_test_scaled = scaler.transform(shifted_test)

    shifted_predictions = model.predict(shifted_test_scaled)

    shifted_accuracy = accuracy_score(y_test, shifted_predictions)

    accuracy_drop = original_accuracy - shifted_accuracy

    original_accuracies[name] = original_accuracy
    shifted_accuracies[name] = shifted_accuracy

    print(f"\n{name}")
    print("Original Accuracy:", original_accuracy)
    print("Shifted Accuracy:", shifted_accuracy)
    print("Accuracy Drop:", accuracy_drop)


# Create shift comparison table
shift_results = []

for name in feature_sets:
    drop = original_accuracies[name] - shifted_accuracies[name]

    shift_results.append(
        {
            "Pooling": name,
            "Original Accuracy": original_accuracies[name],
            "Shifted Accuracy": shifted_accuracies[name],
            "Accuracy Drop": drop,
        }
    )

shift_df = pd.DataFrame(shift_results)

shift_df.to_csv("pooling_shift.csv", index=False)

print("\nShift Sensitivity Results:")
print(shift_df)


# Bar chart
plt.figure(figsize=(9, 5))

plt.bar(shift_df["Pooling"], shift_df["Accuracy Drop"])

plt.title("Accuracy Drop After 1-Pixel Right Shift")
plt.xlabel("Pooling Method")
plt.ylabel("Accuracy Drop")

plt.tight_layout()

plt.savefig("pooling_shift.png", dpi=300)

plt.show()
