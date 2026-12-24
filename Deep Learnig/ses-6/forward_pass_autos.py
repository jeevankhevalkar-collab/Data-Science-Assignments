

import time  # noqa: I001
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# 1. Generate 300 synthetic auto-rickshaw trips
# ---------------------------------------------------------
np.random.seed(42)

n_trips = 300

distance_km = np.random.uniform(0.5, 20, n_trips)
hour = np.random.randint(5, 24, n_trips)       # 5 to 23 inclusive
waiting_min = np.random.uniform(0, 15, n_trips)
rain = np.random.randint(0, 2, n_trips)        # 0 or 1

night_charge = np.where(hour >= 22, 12, 0)
noise = np.random.normal(0, 8, n_trips)

fare_inr = (
    30
    + 14 * distance_km
    + 1.5 * waiting_min
    + 10 * rain
    + night_charge
    + noise
)

trips_df = pd.DataFrame({
    "distance_km": distance_km,
    "hour": hour,
    "waiting_min": waiting_min,
    "rain": rain,
    "fare_inr": fare_inr
})

trips_df.to_csv("auto_trips.csv", index=False)
print("auto_trips.csv saved successfully.")
print("\\nFirst five trips:")
print(trips_df.head())


# Standardise the four input columns to create a 300 x 4 matrix X.
input_columns = ["distance_km", "hour", "waiting_min", "rain"]
scaler = StandardScaler()
X = scaler.fit_transform(trips_df[input_columns])

assert X.shape == (300, 4)
print("\\nStandardised input matrix shape:", X.shape)


# ---------------------------------------------------------
# 2. Matrix-based forward pass
# ---------------------------------------------------------
def create_parameters(layer_sizes, seed=42):
    """Create weights and zero biases for each neural-network layer."""
    np.random.seed(seed)
    weights = []
    biases = []

    for input_size, output_size in zip(layer_sizes[:-1], layer_sizes[1:]):
        weights.append(np.random.normal(0, 0.5, size=(input_size, output_size)))
        biases.append(np.zeros((1, output_size)))

    return weights, biases


def apply_activation(values, activation):
    if activation == "relu":
        return np.maximum(0, values)
    if activation == "linear":
        return values
    raise ValueError(f"Unsupported activation: {activation}")


def forward_pass(X, layer_sizes, activations, seed=42):
    """
    Calculate the output of every layer using matrix multiplication.
    There is no Python loop over individual trips.
    """
    if len(activations) != len(layer_sizes) - 1:
        raise ValueError("Provide one activation for each layer.")

    weights, biases = create_parameters(layer_sizes, seed)
    current = X
    layer_outputs = []

    for weight, bias, activation in zip(weights, biases, activations):
        current = current @ weight + bias
        current = apply_activation(current, activation)
        layer_outputs.append(current)

    return layer_outputs


layer_sizes = [4, 8, 4, 1]
activations = ["relu", "relu", "linear"]

outputs = forward_pass(X, layer_sizes, activations, seed=42)

assert outputs[0].shape == (300, 8)
assert outputs[1].shape == (300, 4)
assert outputs[2].shape == (300, 1)

print("\\nForward-pass output shapes:")
for i, output in enumerate(outputs, start=1):
    print(f"Layer {i}: {output.shape}")


# ---------------------------------------------------------
# 3. Compare per-trip loop version with matrix version
# ---------------------------------------------------------
def forward_pass_loop(X, layer_sizes, activations, seed=42):
    """
    Reference implementation that processes one trip at a time.
    It uses exactly the same weights and biases as forward_pass().
    """
    weights, biases = create_parameters(layer_sizes, seed)

    all_layer_outputs = [
        np.zeros((X.shape[0], layer_size))
        for layer_size in layer_sizes[1:]
    ]

    for trip_index in range(X.shape[0]):
        current = X[trip_index:trip_index + 1]

        for layer_index, (weight, bias, activation) in enumerate(
            zip(weights, biases, activations)
        ):
            current = current @ weight + bias
            current = apply_activation(current, activation)
            all_layer_outputs[layer_index][trip_index] = current[0]

    return all_layer_outputs


def compare_runtime(X_data, trip_count):
    # Matrix version
    start = time.perf_counter()
    matrix_outputs = forward_pass(
        X_data, layer_sizes, activations, seed=42
    )
    matrix_seconds = time.perf_counter() - start

    # One-trip-at-a-time loop version
    start = time.perf_counter()
    loop_outputs = forward_pass_loop(
        X_data, layer_sizes, activations, seed=42
    )
    loop_seconds = time.perf_counter() - start

    # Confirm that both implementations return identical results.
    for matrix_output, loop_output in zip(matrix_outputs, loop_outputs):
        assert np.allclose(matrix_output, loop_output)

    print(
        f"{trip_count:,} trips | "
        f"Loop: {loop_seconds:.6f} seconds | "
        f"Matrix: {matrix_seconds:.6f} seconds"
    )

    return {
        "trips": trip_count,
        "loop_seconds": loop_seconds,
        "matrix_seconds": matrix_seconds
    }


print("\\nRuntime comparison:")
runtime_results = []

runtime_results.append(compare_runtime(X, 300))

X_30000 = np.tile(X, (100, 1))
assert X_30000.shape == (30000, 4)

runtime_results.append(compare_runtime(X_30000, 30000))

runtime_df = pd.DataFrame(
    runtime_results,
    columns=["trips", "loop_seconds", "matrix_seconds"]
)
runtime_df.to_csv("loop_vs_matrix.csv", index=False)

print("\\nloop_vs_matrix.csv saved successfully.")
print(runtime_df)


# ---------------------------------------------------------
# 4. Plot layer activation histograms and zero percentages
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

layer_titles = [
    "Layer 1 Activations (ReLU)",
    "Layer 2 Activations (ReLU)",
    "Layer 3 Activations (Linear)"
]

for index, (ax, layer_output, title) in enumerate(
    zip(axes, outputs, layer_titles)
):
    ax.hist(layer_output.ravel(), bins=30, edgecolor="black")
    ax.set_title(title)
    ax.set_xlabel("Activation value")
    ax.set_ylabel("Frequency")

    if index < 2:
        zero_percentage = np.mean(layer_output == 0) * 100
        print(
            f"Layer {index + 1} exactly-zero outputs: "
            f"{zero_percentage:.2f}%"
        )

plt.tight_layout()
plt.savefig("layer_activations.png", dpi=300, bbox_inches="tight")
plt.show()

print("\\nlayer_activations.png saved successfully.")
print("\\nAll tasks completed successfully.")
