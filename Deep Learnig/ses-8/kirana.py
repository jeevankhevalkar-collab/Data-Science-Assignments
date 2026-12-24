
import time  # noqa: I001
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

# ==========================================
# TASK 1: Generate Kirana Store Data
# ==========================================

temp_c = np.random.uniform(24, 44, 120)

cold_drink_units = (
    5 + 3.2 * (temp_c - 24)
    + np.random.normal(0, 8, 120)
)

df = pd.DataFrame({
    "temp_c": temp_c,
    "cold_drink_units": cold_drink_units
})

df.to_csv("kirana_sales.csv", index=False)

# Standardise temperature
x_mean = np.mean(temp_c)
x_std = np.std(temp_c)

x = (temp_c - x_mean) / x_std
y = cold_drink_units


def gradient_descent(x, y, lr, steps):

    w = 0
    b = 0
    losses = []

    for i in range(steps):

        y_pred = w * x + b
        error = y_pred - y

        dw = np.mean(2 * error * x)
        db = np.mean(2 * error)

        w = w - lr * dw
        b = b - lr * db

        loss = np.mean((y - (w * x + b)) ** 2)
        losses.append(loss)

    return w, b, losses


w, b, losses = gradient_descent(x, y, 0.1, 200)

print("TASK 1")
print("Gradient Descent:", w, b)

poly_w, poly_b = np.polyfit(x, y, 1)

print("Polyfit:", poly_w, poly_b)

print("Weight Difference:", abs(w - poly_w))
print("Bias Difference:", abs(b - poly_b))

print("Match within 0.01:",
      abs(w - poly_w) < 0.01 and
      abs(b - poly_b) < 0.01)


# ==========================================
# TASK 2: Learning Rate Sweep
# ==========================================

learning_rates = [0.001, 0.01, 0.1, 0.5, 1.0, 1.5]

lr_results = []

plt.figure(figsize=(10, 6))

for lr in learning_rates:

    w, b, losses = gradient_descent(x, y, lr, 100)

    losses = np.minimum(losses, 1e12)
    losses = np.maximum(losses, 1e-12)

    plt.plot(losses, label=f"LR = {lr}")

    lr_results.append({
        "learning_rate": lr,
        "final_loss": losses[-1]
    })

plt.yscale("log")
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.title("Learning Rate Comparison")
plt.legend()
plt.grid()
plt.savefig("lr_sweep.png")
plt.show()

lr_df = pd.DataFrame(lr_results)
lr_df.to_csv("lr_sweep.csv", index=False)


# ==========================================
# TASK 3: Local Minima
# ==========================================

def f(x):
    return x**4 - 4*x**2 + x


def derivative(x):
    return 4*x**3 - 8*x + 1


start_points = [-2, -1, 0, 0.3, 1, 2]

end_points = []

for start in start_points:

    current = float(start)

    for i in range(500):
        current = current - 0.01 * derivative(current)

    end_points.append(current)


print("\nTASK 3: Local Minima")

global_starts = []
local_starts = []

for start, end in zip(start_points, end_points):

    print("Start:", start, "End:", end)

    if abs(end - (-1.47)) < abs(end - 1.35):
        global_starts.append(start)
    else:
        local_starts.append(start)

print("Global Minimum Starts:", global_starts)
print("Local Minimum Starts:", local_starts)


# Plot function
x_values = np.linspace(-2.2, 2.2, 500)
y_values = f(x_values)

plt.figure(figsize=(10, 6))

plt.plot(x_values, y_values, label="f(x)")

for start, end in zip(start_points, end_points):

    plt.scatter(start, f(start), marker="o", s=60)
    plt.scatter(end, f(end), marker="X", s=80)

    plt.annotate(
        f"{start} -> {end:.2f}",
        (end, f(end)),
        xytext=(5, 8),
        textcoords="offset points"
    )

plt.xlabel("X")
plt.ylabel("f(X)")
plt.title("Global and Local Minima")
plt.legend()
plt.grid()
plt.savefig("local_minima.png")
plt.show()


# ==========================================
# TASK 4: Batch, Stochastic, Mini-Batch GD
# ==========================================

def train_gd(x, y, method, lr=0.05, epochs=30):

    w = 0
    b = 0

    losses = []

    start_time = time.perf_counter()

    for epoch in range(epochs):

        indices = np.random.permutation(len(x))

        if method == "batch":
            batches = [indices]

        elif method == "stochastic":
            batches = [
                indices[i:i+1]
                for i in range(len(x))
            ]

        elif method == "mini-batch":
            batches = [
                indices[i:i+16]
                for i in range(0, len(x), 16)
            ]

        for batch in batches:

            xb = x[batch]
            yb = y[batch]

            y_pred = w * xb + b
            error = y_pred - yb

            dw = np.mean(2 * error * xb)
            db = np.mean(2 * error)

            w = w - lr * dw
            b = b - lr * db

        # Full dataset MSE
        full_pred = w * x + b

        loss = np.mean((y - full_pred) ** 2)

        losses.append(loss)

    end_time = time.perf_counter()

    seconds = end_time - start_time

    return w, b, losses, seconds


methods = ["batch", "stochastic", "mini-batch"]

family_results = []

plt.figure(figsize=(10, 6))

for method in methods:

    w, b, losses, seconds = train_gd(
        x, y,
        method=method,
        lr=0.05,
        epochs=30
    )

    plt.plot(
        range(1, 31),
        losses,
        marker="o",
        label=method
    )

    family_results.append({
        "method": method,
        "final_mse": losses[-1],
        "seconds": seconds
    })

    print("\nMethod:", method)
    print("Final MSE:", losses[-1])
    print("Time:", seconds)


plt.xlabel("Epochs")
plt.ylabel("Full Data MSE")
plt.title("Gradient Descent Comparison")
plt.legend()
plt.grid()
plt.savefig("gd_family.png")
plt.show()


# Save results
family_df = pd.DataFrame(family_results)

family_df.to_csv("gd_family.csv", index=False)


# ==========================================
# COMPLETED
# ==========================================

print("\nAll Tasks Completed Successfully!")

print("Generated Files:")
print("1. kirana_sales.csv")
print("2. lr_sweep.png")
print("3. lr_sweep.csv")
print("4. local_minima.png")
print("5. gd_family.png")
print("6. gd_family.csv")
