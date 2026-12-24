"""Corrected Section D solution: three-class food order priority ANN."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model

rng = np.random.default_rng(7)
n = 750
hour = rng.integers(0, 24, n)
distance = rng.uniform(1, 30, n)
order_value = rng.uniform(100, 2000, n)
score = 0.08 * distance + 0.015 * (hour >= 18) - 0.0005 * order_value + rng.normal(0, 0.2, n)
labels = np.where(score < 0.7, 0, np.where(score < 1.5, 1, 2))
X = np.column_stack([hour, distance, order_value]).astype("float32")
y = to_categorical(labels, num_classes=3)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=labels
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    Dense(64, activation="relu", input_shape=(3,)),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(3, activation="softmax")
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
history = model.fit(
    X_train, y_train, epochs=20, validation_split=0.2,
    batch_size=32, verbose=1
)
model.save("food_priority_model.keras")
loaded_model = load_model("food_priority_model.keras")
test_loss, test_accuracy = loaded_model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

sample = scaler.transform(np.array([[18, 8.0, 650.0]], dtype="float32"))
prediction = loaded_model.predict(sample, verbose=0)[0]
class_names = ["Low", "Medium", "High"]
print("Test prediction:", class_names[int(np.argmax(prediction))])
print("Probabilities:", prediction)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["loss"], label="Training Loss")
axes[0].plot(history.history["val_loss"], label="Validation Loss")
axes[0].set_title("Loss Curves")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(history.history["accuracy"], label="Training Accuracy")
axes[1].plot(history.history["val_accuracy"], label="Validation Accuracy")
axes[1].set_title("Accuracy Curves")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
plt.tight_layout()
plt.savefig("section_D_training_curves.png")
plt.show()
