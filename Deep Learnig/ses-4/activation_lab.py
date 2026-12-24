
import numpy as np  # noqa: I001
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# TASK 3: Generate Society Power Dataset
# ==========================================

np.random.seed(42)

days = np.arange(1, 366)

yearly_wave = 80 * np.sin(
    2 * np.pi * (days - 45) / 365
)

noise = np.random.normal(0, 25, 365)

units_kwh = 450 + yearly_wave + noise

mean = units_kwh.mean()
std = units_kwh.std()

units_z = (units_kwh - mean) / std

data = pd.DataFrame({
    "units_kwh": units_kwh,
    "units_z": units_z
})

data.to_csv("society_power.csv", index=False)

# Power Consumption Chart
plt.figure(figsize=(10, 5))
plt.plot(days, units_kwh)
plt.xlabel("Day of Year")
plt.ylabel("Units (kWh)")
plt.title("Shivam Residency - Daily Power Consumption")
plt.grid()
plt.savefig("society_power.png")
plt.show()

print("Society Power Dataset Created!")


# ==========================================
# TASK 1: Vanishing Gradient
# ==========================================

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


def tanh_derivative(x):
    t = np.tanh(x)
    return 1 - t ** 2


def relu_derivative(x):
    return (x > 0).astype(float)


activations = {
    "Sigmoid": (sigmoid, sigmoid_derivative),
    "Tanh": (np.tanh, tanh_derivative),
    "ReLU": (lambda x: np.maximum(0, x), relu_derivative)
}

plt.figure(figsize=(10, 6))

for name, (activation, derivative) in activations.items():

    current = units_z.copy()
    gradients = np.ones(len(units_z))
    mean_gradients = []

    for layer in range(10):

        local_derivative = derivative(current)

        gradients *= local_derivative

        mean_gradients.append(
            np.mean(np.abs(gradients))
        )

        current = activation(current)

    plt.plot(
        range(1, 11),
        np.array(mean_gradients) + 1e-12,
        marker="o",
        label=name
    )

plt.yscale("log")
plt.xlabel("Layer")
plt.ylabel("Mean Gradient (Log Scale)")
plt.title("Vanishing Gradient Comparison")
plt.xticks(range(1, 11))
plt.legend()
plt.grid()
plt.savefig("vanishing_gradient.png")
plt.show()


# ==========================================
# TASK 2: Dead ReLU Report
# ==========================================

biases = [0, -1, -2, -3]

dead_percentages = []

for bias in biases:

    output = np.maximum(0, units_z + bias)

    dead_percentage = np.mean(output == 0) * 100

    dead_percentages.append(dead_percentage)

dead_relu_data = pd.DataFrame({
    "bias": biases,
    "dead_relu_percentage": dead_percentages
})

dead_relu_data.to_csv(
    "dead_relu_table.csv",
    index=False
)

print("\nDead ReLU Report:")
print(dead_relu_data)

# Bar Chart
plt.figure(figsize=(8, 5))

plt.bar(
    dead_relu_data["bias"].astype(str),
    dead_relu_data["dead_relu_percentage"]
)

plt.xlabel("Bias")
plt.ylabel("Dead ReLU Percentage")
plt.title("Dead ReLU Analysis")
plt.grid(axis="y")
plt.savefig("dead_relu_pct.png")
plt.show()


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\nAll Tasks Completed Successfully!")

print("\nGenerated Files:")
print("1. society_power.csv")
print("2. society_power.png")
print("3. vanishing_gradient.png")
print("4. dead_relu_table.csv")
print("5. dead_relu_pct.png")
