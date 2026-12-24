
import numpy as np  # noqa: I001
import pandas as pd
import matplotlib.pyplot as plt
import json

# ==========================================
# TASK 1: Coaching Students Dataset
# ==========================================

np.random.seed(7)

data = pd.DataFrame({
    "attendance_pct": np.random.randint(40, 101, 200),
    "avg_test_score": np.random.randint(20, 101, 200)
})

data["passed"] = (
    0.5 * data["attendance_pct"]
    + 0.5 * data["avg_test_score"] >= 65
).astype(int)

data.to_csv("coaching_pass.csv", index=False)

# Scatter Chart
plt.figure(figsize=(8, 5))

plt.scatter(
    data[data["passed"] == 1]["attendance_pct"],
    data[data["passed"] == 1]["avg_test_score"],
    label="Passed"
)

plt.scatter(
    data[data["passed"] == 0]["attendance_pct"],
    data[data["passed"] == 0]["avg_test_score"],
    label="Failed"
)

plt.xlabel("Attendance Percentage")
plt.ylabel("Average Test Score")
plt.title("Coaching Students Result")
plt.legend()
plt.grid()
plt.savefig("coaching_scatter.png")
plt.show()


# ==========================================
# TASK 2: NumPy Perceptron
# ==========================================

X = data[["attendance_pct", "avg_test_score"]].values
y = data["passed"].values

# Min-Max Scaling
X_min = X.min(axis=0)
X_max = X.max(axis=0)

X_scaled = (X - X_min) / (X_max - X_min)

weights = np.zeros(2)
bias = 0.0
learning_rate = 0.1

errors_per_epoch = []

for epoch in range(200):

    errors = 0

    for i in range(len(X_scaled)):

        weighted_sum = np.dot(X_scaled[i], weights) + bias

        prediction = 1 if weighted_sum >= 0 else 0

        error = y[i] - prediction

        if error != 0:
            weights += learning_rate * error * X_scaled[i]
            bias += learning_rate * error
            errors += 1

    errors_per_epoch.append(errors)

    if errors == 0:
        break

print("\nPerceptron Training Stopped at Epoch:", epoch + 1)

# Error Chart
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(errors_per_epoch) + 1), errors_per_epoch, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Number of Errors")
plt.title("Perceptron Errors Per Epoch")
plt.grid()
plt.savefig("perceptron_errors.png")
plt.show()


# ==========================================
# TASK 3: XOR Dataset and Perceptron
# ==========================================

np.random.seed(7)

combinations = [
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1)
]

xor_rows = []

for a, b in combinations:
    for i in range(50):

        label = int(a != b)

        noisy_a = a + np.random.normal(0, 0.1)
        noisy_b = b + np.random.normal(0, 0.1)

        xor_rows.append([noisy_a, noisy_b, label])

xor_data = pd.DataFrame(
    xor_rows,
    columns=[
        "attends_doubt_class",
        "takes_mock_test",
        "extra_credit"
    ]
)

xor_data.to_csv("coaching_xor.csv", index=False)

X_xor = xor_data[
    ["attends_doubt_class", "takes_mock_test"]
].values

y_xor = xor_data["extra_credit"].values

# Perceptron Training for 100 Epochs
np.random.seed(7)

xor_weights = np.random.uniform(-1, 1, 2)
xor_bias = np.random.uniform(-1, 1)

xor_lr = 0.1
xor_accuracies = []

for epoch in range(100):

    for i in range(len(X_xor)):

        z = np.dot(X_xor[i], xor_weights) + xor_bias

        prediction = 1 if z >= 0 else 0

        error = y_xor[i] - prediction

        xor_weights += xor_lr * error * X_xor[i]
        xor_bias += xor_lr * error

    predictions = (
        np.dot(X_xor, xor_weights) + xor_bias >= 0
    ).astype(int)

    accuracy = np.mean(predictions == y_xor)

    xor_accuracies.append(accuracy)

best_accuracy = max(xor_accuracies)

print("\nXOR Perceptron Best Accuracy:", best_accuracy)

assert best_accuracy < 1.0, "XOR Perceptron should not reach 100% accuracy!"

# XOR Accuracy Chart
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, 101),
    xor_accuracies,
    marker="."
)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("XOR Perceptron Accuracy")
plt.grid()
plt.savefig("xor_accuracy.png")
plt.show()


# ==========================================
# TASK 4: Multilayer Perceptron for XOR
# ==========================================

# Hidden neuron 1: Fires when either input is ON (OR)
# Hidden neuron 2: Fires only when both inputs are ON (AND)

W1 = np.array([
    [1, 1],
    [1, 1]
])

b1 = np.array([-0.5, -1.5])

# Output neuron: OR - 2 * AND = XOR
W2 = np.array([1, -2])
b2 = -0.5


def step(x):
    return (x >= 0).astype(int)


# Forward Pass
hidden_input = np.dot(X_xor, W1) + b1
hidden_output = step(hidden_input)

output_input = np.dot(hidden_output, W2) + b2
mlp_predictions = step(output_input)

mlp_accuracy = np.mean(mlp_predictions == y_xor)

print("\nMLP XOR Accuracy:", mlp_accuracy)

assert mlp_accuracy >= 0.95, "MLP accuracy must be at least 95%!"

# Save Weights
mlp_weights = {
    "W1": W1.tolist(),
    "b1": b1.tolist(),
    "W2": W2.tolist(),
    "b2": float(b2)
}

with open("xor_mlp_weights.json", "w") as f:
    json.dump(mlp_weights, f, indent=4)


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\nAll Tasks Completed Successfully!")

print("\nGenerated Files:")
print("1. coaching_pass.csv")
print("2. coaching_scatter.png")
print("3. perceptron_errors.png")
print("4. coaching_xor.csv")
print("5. xor_accuracy.png")
print("6. xor_mlp_weights.json")
