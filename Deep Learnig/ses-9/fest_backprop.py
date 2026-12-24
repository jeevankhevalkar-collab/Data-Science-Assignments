
import numpy as np  # noqa: I001
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# TASK 1: Generate College Fest Dataset
# ==========================================

np.random.seed(42)

n = 400

ticket_price = np.random.uniform(0, 500, n)
hostel_resident = np.random.randint(0, 2, n)
events_registered = np.random.randint(1, 7, n)
friends_attending = np.random.randint(0, 9, n)

# Logistic Rule
z = (
    -2.5
    - 0.004 * ticket_price
    + 1.2 * hostel_resident
    + 0.8 * events_registered
    + 0.25 * friends_attending
)

probability = 1 / (1 + np.exp(-z))

attended = np.random.binomial(1, probability)

df = pd.DataFrame({
    "ticket_price_inr": ticket_price,
    "hostel_resident": hostel_resident,
    "events_registered": events_registered,
    "friends_attending": friends_attending,
    "attended": attended
})

df.to_csv("fest_attendance.csv", index=False)

print("Dataset Created Successfully")
print(df.head())


# Standardisation
X = df.iloc[:, :-1].values.astype(np.float64)
y = df.iloc[:, -1].values.reshape(-1, 1).astype(np.float64)

X_mean = X.mean(axis=0)
X_std = X.std(axis=0)

X = (X - X_mean) / X_std


# ==========================================
# Activation Functions
# ==========================================

def tanh(x):
    return np.tanh(x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def binary_cross_entropy(y, pred):

    eps = 1e-12
    pred = np.clip(pred, eps, 1 - eps)

    return -np.mean(
        y * np.log(pred)
        + (1 - y) * np.log(1 - pred)
    )


# ==========================================
# TASK 1: 4-6-1 Neural Network
# ==========================================

np.random.seed(42)

W1 = np.random.randn(4, 6) * 0.1
b1 = np.zeros((1, 6))

W2 = np.random.randn(6, 1) * 0.1
b2 = np.zeros((1, 1))


def forward_pass(X, W1, b1, W2, b2):

    z1 = X @ W1 + b1
    a1 = tanh(z1)

    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    return z1, a1, z2, a2


def backward_pass(X, y, W1, b1, W2, b2):

    z1, a1, z2, a2 = forward_pass(  # noqa: RUF059
        X, W1, b1, W2, b2
    )

    m = len(X)

    # Output Layer
    dz2 = (a2 - y) / m

    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)

    # Hidden Layer
    da1 = dz2 @ W2.T

    dz1 = da1 * (1 - a1 ** 2)

    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2


# Training
lr = 0.5
epochs = 500

loss_history = []

for epoch in range(epochs):

    z1, a1, z2, a2 = forward_pass(
        X, W1, b1, W2, b2
    )

    loss = binary_cross_entropy(y, a2)

    loss_history.append(loss)

    dW1, db1, dW2, db2 = backward_pass(
        X, y, W1, b1, W2, b2
    )

    W1 -= lr * dW1
    b1 -= lr * db1

    W2 -= lr * dW2
    b2 -= lr * db2


print("\nTASK 1: Training Completed")
print("Final Loss:", loss_history[-1])

plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy")
plt.title("Fest Attendance Training Loss")
plt.grid()
plt.savefig("fest_loss.png")
plt.show()


# ==========================================
# TASK 2: Numerical Gradient Checking
# ==========================================

print("\nTASK 2: Gradient Checking")

X_check = X[:100]
y_check = y[:100]

# Analytic Gradients
aW1, ab1, aW2, ab2 = backward_pass(
    X_check, y_check, W1, b1, W2, b2
)


def calculate_loss(X, y, W1, b1, W2, b2):

    _, _, _, pred = forward_pass(
        X, W1, b1, W2, b2
    )

    return binary_cross_entropy(y, pred)


epsilon = 1e-5

nW1 = np.zeros_like(W1)
nW2 = np.zeros_like(W2)

# Numerical W1
for i in range(W1.shape[0]):

    for j in range(W1.shape[1]):

        original = W1[i, j]

        W1[i, j] = original + epsilon

        loss_plus = calculate_loss(
            X_check, y_check, W1, b1, W2, b2
        )

        W1[i, j] = original - epsilon

        loss_minus = calculate_loss(
            X_check, y_check, W1, b1, W2, b2
        )

        nW1[i, j] = (
            loss_plus - loss_minus
        ) / (2 * epsilon)

        W1[i, j] = original


# Numerical W2
for i in range(W2.shape[0]):

    for j in range(W2.shape[1]):

        original = W2[i, j]

        W2[i, j] = original + epsilon

        loss_plus = calculate_loss(
            X_check, y_check, W1, b1, W2, b2
        )

        W2[i, j] = original - epsilon

        loss_minus = calculate_loss(
            X_check, y_check, W1, b1, W2, b2
        )

        nW2[i, j] = (
            loss_plus - loss_minus
        ) / (2 * epsilon)

        W2[i, j] = original


def relative_error(a, n):

    return (
        np.linalg.norm(a - n)
        / (np.linalg.norm(a) + np.linalg.norm(n))
    )


error_W1 = relative_error(aW1, nW1)
error_W2 = relative_error(aW2, nW2)

print("W1 Error:", error_W1)
print("W2 Error:", error_W2)

assert error_W1 < 1e-6
assert error_W2 < 1e-6

print("Gradient Checking Passed!")


# ==========================================
# TASK 3: Deep Neural Network
# Vanishing and Exploding Gradients
# ==========================================

print("\nTASK 3: Deep Neural Network")



def deep_network_gradients(X, activation, weight_std):

    layer_sizes = [X.shape[1]] + [8] * 10

    weights = []
    biases = []

    # Initialize weights and biases
    for i in range(10):

        W = np.random.normal(
            0,
            weight_std,
            (layer_sizes[i], layer_sizes[i + 1])
        )

        weights.append(W)
        biases.append(np.zeros((1, 8)))

    activations = [X]
    z_values = []

    # Forward Pass
    for i in range(10):

        z = activations[-1] @ weights[i] + biases[i]

        z_values.append(z)

        if activation == "sigmoid":
            a = sigmoid(z)
        else:
            a = np.maximum(0, z)

        activations.append(a)

    # Backward Pass
    delta = np.ones_like(activations[-1])

    gradients = []

    for i in reversed(range(10)):

        # Calculate weight gradient
        dW = activations[i].T @ delta / len(X)

        gradients.append(np.mean(np.abs(dW)))

        # Apply activation derivative BEFORE propagating
        if activation == "sigmoid":

            a = activations[i + 1]
            delta = delta * a * (1 - a)

        else:

            delta = delta * (z_values[i] > 0)

        # Propagate to previous layer
        delta = delta @ weights[i].T

    return gradients[::-1]



np.random.seed(42)

conditions = [
    ("Sigmoid N(0,0.5)", "sigmoid", 0.5),
    ("ReLU N(0,0.5)", "relu", 0.5),
    ("ReLU N(0,3)", "relu", 3)
]

plt.figure(figsize=(10, 6))

for label, activation, std in conditions:

    gradients = deep_network_gradients(
        X, activation, std
    )

    gradients = np.maximum(
        gradients, 1e-15
    )

    plt.plot(
        range(1, 11),
        gradients,
        marker="o",
        label=label
    )

plt.yscale("log")
plt.xlabel("Layer")
plt.ylabel("Mean Absolute Weight Gradient")
plt.title("Vanishing and Exploding Gradients")
plt.legend()
plt.grid()
plt.savefig("depth_gradients.png")
plt.show()

print("Deep Network Completed!")


# ==========================================
# TASK 4: TensorFlow Gradient Verification
# ==========================================

print("\nTASK 4: TensorFlow Verification")

import tensorflow as tf

# Convert to float64
tf_X = tf.constant(X, dtype=tf.float64)
tf_y = tf.constant(y, dtype=tf.float64)

tf_W1 = tf.Variable(W1, dtype=tf.float64)
tf_b1 = tf.Variable(b1, dtype=tf.float64)

tf_W2 = tf.Variable(W2, dtype=tf.float64)
tf_b2 = tf.Variable(b2, dtype=tf.float64)


with tf.GradientTape() as tape:

    z1 = tf.matmul(tf_X, tf_W1) + tf_b1

    a1 = tf.math.tanh(z1)

    z2 = tf.matmul(a1, tf_W2) + tf_b2

    a2 = tf.math.sigmoid(z2)

    # Same BCE formula as NumPy
    eps = tf.constant(1e-12, dtype=tf.float64)

    a2_clipped = tf.clip_by_value(
        a2, eps, 1 - eps
    )

    tf_loss = -tf.reduce_mean(
        tf_y * tf.math.log(a2_clipped)
        + (1 - tf_y) * tf.math.log(1 - a2_clipped)
    )


tf_dW1, tf_db1, tf_dW2, tf_db2 = tape.gradient(
    tf_loss,
    [tf_W1, tf_b1, tf_W2, tf_b2]
)


# NumPy Gradients
np_dW1, np_db1, np_dW2, np_db2 = backward_pass(
    X, y, W1, b1, W2, b2
)

print("TensorFlow Loss:", tf_loss.numpy())

print(
    "W1 Difference:",
    np.max(np.abs(np_dW1 - tf_dW1.numpy()))
)

print(
    "W2 Difference:",
    np.max(np.abs(np_dW2 - tf_dW2.numpy()))
)

assert np.allclose(
    np_dW1,
    tf_dW1.numpy(),
    atol=1e-8
)

assert np.allclose(
    np_dW2,
    tf_dW2.numpy(),
    atol=1e-8
)

print("TensorFlow Gradient Verification Passed!")


# ==========================================
# COMPLETED
# ==========================================

print("\nALL TASKS COMPLETED SUCCESSFULLY!")

print("\nGenerated Files:")
print("1. fest_attendance.csv")
print("2. fest_loss.png")
print("3. depth_gradients.png")
