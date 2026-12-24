
import numpy as np  # noqa: I001
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# TASK 4: Generate UPI Dataset
# ==========================================

np.random.seed(42)

data = pd.DataFrame({
    "amount_inr": np.random.randint(50, 20001, 500),
    "txn_last_hour": np.random.randint(0, 11, 500)
})

data["flagged"] = (
    data["amount_inr"] / 20000
    + data["txn_last_hour"] / 10 > 1.1
).astype(int)

# Flip 10 random labels (2%)
flip_indices = np.random.choice(data.index, 10, replace=False)

data.loc[flip_indices, "flagged"] = (
    1 - data.loc[flip_indices, "flagged"]
)

data.to_csv("upi_txn.csv", index=False)

print("UPI Dataset Created!")
print(data.head())


# ==========================================
# TASK 1: Single Artificial Neuron
# ==========================================

X = data[["amount_inr", "txn_last_hour"]].values
y = data["flagged"].values

# Min-Max Scaling
X_min = X.min(axis=0)
X_max = X.max(axis=0)

X_scaled = (X - X_min) / (X_max - X_min)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def neuron(x, w, b):
    return sigmoid(np.dot(x, w) + b)


# Hand-tuning search over candidate weights and bias
best_accuracy = 0
best_w = None
best_b = None

for w1 in np.arange(-15, 15.1, 0.5):
    for w2 in np.arange(-15, 15.1, 0.5):
        for b in np.arange(-15, 15.1, 0.5):

            w = np.array([w1, w2])

            probabilities = neuron(X_scaled, w, b)
            predictions = (probabilities >= 0.5).astype(int)

            accuracy = np.mean(predictions == y)

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_w = w.copy()
                best_b = b

print("\nBest Neuron Values")
print("Weights:", best_w)
print("Bias:", best_b)
print("Accuracy:", best_accuracy * 100, "%")

if best_accuracy < 0.94:
    print("Warning: 94% accuracy was not achieved.")


# ==========================================
# TASK 2: Decision Boundaries
# ==========================================

plt.figure(figsize=(10, 7))

plt.scatter(
    X_scaled[y == 0, 0],
    X_scaled[y == 0, 1],
    label="Not Flagged",
    alpha=0.6
)

plt.scatter(
    X_scaled[y == 1, 0],
    X_scaled[y == 1, 1],
    label="Flagged",
    alpha=0.6
)

biases = [
    0,
    best_b,
    best_b - 0.5
]

x1 = np.linspace(0, 1, 200)

for bias in biases:

    predictions = (
        neuron(X_scaled, best_w, bias) >= 0.5
    ).astype(int)

    accuracy = np.mean(predictions == y)

    if best_w[1] != 0:
        x2 = -(best_w[0] * x1 + bias) / best_w[1]

        plt.plot(
            x1,
            x2,
            label=f"Bias={bias:.2f}, Accuracy={accuracy*100:.2f}%"
        )

plt.xlabel("Scaled Amount")
plt.ylabel("Scaled Transactions Last Hour")
plt.title("UPI Neuron Decision Boundaries")
plt.legend()
plt.grid()
plt.savefig("bias_boundaries.png")
plt.show()


# ==========================================
# TASK 3: Weight Initialization Comparison
# ==========================================

np.random.seed(42)

# 500 rows, 2 scaled features + 18 noise features
noise = np.random.normal(0, 1, (500, 18))

X_20 = np.hstack((X_scaled, noise))

input_size = 20
layer_size = 100
number_of_layers = 6

initializations = {
    "Zero": "zero",
    "Random Normal": "random",
    "Xavier Uniform": "xavier",
    "He Normal": "he"
}

activation_stds = {}

for name, method in initializations.items():

    np.random.seed(42)

    activations = X_20.copy()
    std_values = []

    fan_in = input_size

    for layer in range(number_of_layers):

        fan_out = layer_size

        if method == "zero":
            weights = np.zeros((fan_in, fan_out))

        elif method == "random":
            weights = np.random.normal(
                0, 1, (fan_in, fan_out)
            )

        elif method == "xavier":
            limit = np.sqrt(6 / (fan_in + fan_out))

            weights = np.random.uniform(
                -limit,
                limit,
                (fan_in, fan_out)
            )

        elif method == "he":
            std = np.sqrt(2 / fan_in)

            weights = np.random.normal(
                0, std, (fan_in, fan_out)
            )

        bias = np.zeros(fan_out)

        z = np.dot(activations, weights) + bias

        if method == "he":
            activations = np.maximum(0, z)
        else:
            activations = np.tanh(z)

        std_values.append(np.std(activations))

        fan_in = fan_out

    activation_stds[name] = std_values


# Plot Activation Standard Deviations
plt.figure(figsize=(10, 6))

for name, values in activation_stds.items():

    plt.plot(
        range(1, number_of_layers + 1),
        values,
        marker="o",
        label=name
    )

plt.xlabel("Layer")
plt.ylabel("Activation Standard Deviation")
plt.title("Activation Standard Deviation by Initialization")
plt.xticks(range(1, 7))
plt.legend()
plt.grid()
plt.savefig("init_activation_std.png")
plt.show()


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\nAll Tasks Completed!")

print("\nGenerated Files:")
print("1. upi_txn.csv")
print("2. bias_boundaries.png")
print("3. init_activation_std.png")
