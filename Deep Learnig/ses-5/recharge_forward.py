
import numpy as np  # noqa: I001
import pandas as pd
import json

from advanced_activations import leaky_relu, gelu, softmax

# --------------------------------
# 1. Generate Telecom Data
# --------------------------------

np.random.seed(42)

data = pd.DataFrame({
    "monthly_data_gb": np.random.uniform(0, 60, 300),
    "monthly_call_min": np.random.uniform(0, 1500, 300),
    "sms_count": np.random.uniform(0, 100, 300)
})

data["plan"] = pd.cut(
    data["monthly_data_gb"],
    bins=[-np.inf, 10, 30, np.inf],
    labels=["Basic", "Standard", "Premium"],
    right=False
)

data.to_csv("recharge_usage.csv", index=False)

print("Recharge usage data saved!")

# --------------------------------
# 2. choose_activation Function
# --------------------------------

def choose_activation(layer_role, task, zero_pct=0):

    if layer_role == "output":

        if task == "binary":
            return "sigmoid"

        elif task == "multi-class":
            return "softmax"

        elif task == "regression":
            return "linear"

    elif layer_role == "hidden":

        if zero_pct > 30:
            return "leaky_relu"
        else:
            return "relu"

    raise ValueError("Invalid layer_role or task")


# Six assertions
assert choose_activation("output", "binary") == "sigmoid"
assert choose_activation("output", "multi-class") == "softmax"
assert choose_activation("output", "regression") == "linear"
assert choose_activation("hidden", "binary", 40) == "leaky_relu"
assert choose_activation("hidden", "binary", 30) == "relu"
assert choose_activation("hidden", "binary", 10) == "relu"

# --------------------------------
# 3. Standardize Usage Columns
# --------------------------------

X = data[
    ["monthly_data_gb", "monthly_call_min", "sms_count"]
].values

X = (X - X.mean(axis=0)) / X.std(axis=0)

# --------------------------------
# 4. Calculate Actual Zero %
# --------------------------------

# First hidden layer: 3 neurons
np.random.seed(42)

W1 = np.random.normal(0, 0.5, (3, 8))
b1 = np.full((1, 8), -1)

hidden1_raw = np.dot(X, W1) + b1
hidden1_relu = np.maximum(0, hidden1_raw)

zero_pct = np.mean(hidden1_relu == 0) * 100

print("First hidden layer zero percentage:", zero_pct)

# --------------------------------
# 5. Save Network Activation Plan
# --------------------------------

network_spec = {
    "input_layer": "linear",
    "hidden_layer_1": choose_activation(
        "hidden", "multi-class", zero_pct
    ),
    "hidden_layer_2": "gelu",
    "output_layer": choose_activation(
        "output", "multi-class"
    )
}

with open("plan_network_spec.json", "w") as file:
    json.dump(network_spec, file, indent=4)

print("Network specification saved!")

# --------------------------------
# 6. 3-8-6-3 Forward Pass
# --------------------------------

np.random.seed(42)

W1 = np.random.normal(0, 0.5, (3, 8))
b1 = np.zeros((1, 8))

W2 = np.random.normal(0, 0.5, (8, 6))
b2 = np.zeros((1, 6))

W3 = np.random.normal(0, 0.5, (6, 3))
b3 = np.zeros((1, 3))

# Layer 1: Leaky ReLU
Z1 = np.dot(X, W1) + b1
A1 = leaky_relu(Z1)

# Layer 2: GELU
Z2 = np.dot(A1, W2) + b2
A2 = gelu(Z2)

# Output Layer: Softmax
Z3 = np.dot(A2, W3) + b3
A3 = softmax(Z3)

# --------------------------------
# 7. Save Probabilities
# --------------------------------

probabilities = pd.DataFrame(
    A3,
    columns=["Basic", "Standard", "Premium"]
)

probabilities.to_csv("plan_probs.csv", index=False)

assert A3.shape == (300, 3)
assert np.allclose(A3.sum(axis=1), 1)

print("Plan probabilities saved!")
print(probabilities.head())

print("All assignment tasks completed successfully!")
