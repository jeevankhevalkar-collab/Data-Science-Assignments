"""Train a 3-class Keras ANN and save model plus history for Task 3/4."""
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

rng = np.random.default_rng(42)
n = 900
hour = rng.integers(0, 24, n)
day = rng.integers(0, 7, n)
temperature = rng.uniform(10, 45, n)

# Synthetic class rule: demand rises around lunch/evening and on weekends.
score = (
    1.2 * np.isin(hour, [11, 12, 13, 18, 19, 20]).astype(float)
    + 0.7 * (day >= 5).astype(float)
    + 0.025 * (temperature - 25)
    + rng.normal(0, 0.35, n)
)
labels = np.where(score < 0.45, 0, np.where(score < 1.25, 1, 2))
X = np.column_stack([hour, day, temperature]).astype("float32")
y = to_categorical(labels, num_classes=3)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=labels
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Save scaler because inference must use the same scaling.
import joblib
joblib.dump(scaler, "demand_scaler.pkl")

model = Sequential([
    Dense(64, activation="relu", input_shape=(3,)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(3, activation="softmax")
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
history = model.fit(
    X_train, y_train, epochs=30, batch_size=32,
    validation_split=0.2, verbose=1
)
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Final test accuracy: {accuracy * 100:.2f}%")
model.save("demand_model.keras")

with open("demand_history.json", "w", encoding="utf-8") as f:
    json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f)

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("task3_accuracy.png")
plt.show()

# Test prediction
sample = scaler.transform(np.array([[19, 5, 32]], dtype="float32"))
print("Test prediction probabilities:", model.predict(sample, verbose=0)[0])
