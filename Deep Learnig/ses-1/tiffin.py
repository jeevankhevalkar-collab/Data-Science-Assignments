
import numpy as np  # noqa: I001
import pandas as pd
import json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# 1. Generate Dataset
np.random.seed(42)

data = pd.DataFrame({
    "distance_km": np.random.randint(1, 13, 600),
    "items_count": np.random.randint(1, 7, 600),
    "rain": np.random.randint(0, 2, 600),
    "prep_minutes": np.random.randint(10, 41, 600)
})

noise = np.random.normal(0, 4, 600)

late_value = (
    data["prep_minutes"]
    + 3 * data["distance_km"]
    + 4 * data["rain"]
    + noise
)

data["late"] = (late_value > 45).astype(int)

data.to_csv(BASE_DIR / "tiffin_late.csv", index=False)

# 2. Train-Test Split
features = ["distance_km", "items_count", "rain", "prep_minutes"]

X = data[features].values
y = data["late"].values

X_train = X[:480]
X_test = X[480:]

y_train = y[:480]
y_test = y[480:]

# 3. Standardisation
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

std[std == 0] = 1

X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

# 4. Artificial Neuron
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

np.random.seed(42)

best_accuracy = 0
best_weights = None
best_bias = None

for i in range(2000):

    weights = np.random.uniform(-1, 1, 4)
    bias = np.random.uniform(-1, 1)

    probabilities = sigmoid(
        np.dot(X_train_scaled, weights) + bias
    )

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_train, predictions)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_weights = weights.copy()
        best_bias = bias

# Neuron Test
neuron_test_prob = sigmoid(
    np.dot(X_test_scaled, best_weights) + best_bias
)

neuron_test_pred = (neuron_test_prob >= 0.5).astype(int)

neuron_test_accuracy = accuracy_score(
    y_test, neuron_test_pred
)

# 5. Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)

lr_train_pred = lr.predict(X_train_scaled)
lr_test_pred = lr.predict(X_test_scaled)

lr_train_accuracy = accuracy_score(y_train, lr_train_pred)
lr_test_accuracy = accuracy_score(y_test, lr_test_pred)

# 6. Results
results = pd.DataFrame({
    "model": ["Artificial Neuron", "Logistic Regression"],
    "train_accuracy": [best_accuracy, lr_train_accuracy],
    "test_accuracy": [neuron_test_accuracy, lr_test_accuracy]
})

results.to_csv(BASE_DIR / "workflow_results.csv", index=False)

# 7. Save Neuron
model_data = {
    "weights": best_weights.tolist(),
    "bias": float(best_bias),
    "mean": mean.tolist(),
    "std": std.tolist()
}

with open(BASE_DIR / "late_neuron.json", "w") as f:
    json.dump(model_data, f, indent=4)

print("Dataset Generated Successfully!")
print("\nNeuron Train Accuracy:", best_accuracy)
print("Neuron Test Accuracy:", neuron_test_accuracy)
print("\nLogistic Regression Train Accuracy:", lr_train_accuracy)
print("Logistic Regression Test Accuracy:", lr_test_accuracy)

print("\nWorkflow Results:")
print(results)

print("\nAll files saved successfully!")
