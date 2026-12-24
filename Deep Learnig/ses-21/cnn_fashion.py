import numpy as np  # noqa: I001 # type: ignore
import pandas as pd  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
import seaborn as sns  # noqa: F401 # type: ignore
import time

import tensorflow as tf  # noqa: F401 # type: ignore
from tensorflow import keras  # type: ignore
from tensorflow.keras import layers  # type: ignore

from sklearn.metrics import confusion_matrix  # type: ignore


# 1. Load Fashion-MNIST Dataset

keras.utils.set_random_seed(42)

(X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

X_train = X_train[:12000].astype("float32") / 255.0
y_train = y_train[:12000]

X_test = X_test.astype("float32") / 255.0

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

X_train_final = X_train[:10000]
y_train_final = y_train[:10000]

X_val = X_train[10000:12000]
y_val = y_train[10000:12000]


class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


# Timing Callback


class TimeHistory(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_times.append(time.time() - self.start_time)


# 2. CNN Model 1


def build_cnn1():

    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    return model


keras.utils.set_random_seed(42)

cnn1 = build_cnn1()
cnn1.summary()

time_cnn1 = TimeHistory()

history1 = cnn1.fit(
    X_train_final,
    y_train_final,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=64,
    callbacks=[time_cnn1],
)

test_loss1, test_acc1 = cnn1.evaluate(X_test, y_test, verbose=0)


# 3. CNN Model 2: BatchNormalization + Dropout


def build_cnn2():

    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, 3),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    return model


keras.utils.set_random_seed(42)

cnn2 = build_cnn2()
cnn2.summary()

time_cnn2 = TimeHistory()

history2 = cnn2.fit(
    X_train_final,
    y_train_final,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=64,
    callbacks=[time_cnn2],
)

test_loss2, test_acc2 = cnn2.evaluate(X_test, y_test, verbose=0)


# Validation Accuracy Chart

plt.figure(figsize=(9, 5))

plt.plot(history1.history["val_accuracy"], marker="o", label="CNN 1")

plt.plot(
    history2.history["val_accuracy"], marker="o", label="CNN 2 (BatchNorm + Dropout)"
)

plt.title("CNN Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("cnn_variants.png", dpi=300)
plt.show()


# 4. Dense Model


def build_dense():

    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    return model


keras.utils.set_random_seed(42)

dense_model = build_dense()
dense_model.summary()

time_dense = TimeHistory()

dense_history = dense_model.fit(
    X_train_final,
    y_train_final,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=64,
    callbacks=[time_dense],
)

dense_loss, dense_acc = dense_model.evaluate(X_test, y_test, verbose=0)


# Save CNN vs Dense Results

results = pd.DataFrame(
    {
        "Model": ["Dense", "CNN 1", "CNN 2"],
        "Parameters": [
            dense_model.count_params(),
            cnn1.count_params(),
            cnn2.count_params(),
        ],
        "Test Accuracy": [dense_acc, test_acc1, test_acc2],
        "Seconds Per Epoch": [
            np.mean(time_dense.epoch_times),
            np.mean(time_cnn1.epoch_times),
            np.mean(time_cnn2.epoch_times),
        ],
    }
)

results.to_csv("cnn_vs_dense.csv", index=False)

print("\nCNN vs Dense Results:")
print(results)


# 5. Select Better CNN

if test_acc1 >= test_acc2:
    best_cnn = cnn1
    best_cnn_name = "CNN 1"
else:
    best_cnn = cnn2
    best_cnn_name = "CNN 2"

print("\nBetter CNN:", best_cnn_name)

test_loss, best_test_acc = best_cnn.evaluate(X_test, y_test, verbose=0)

print("Better CNN Test Accuracy:", best_test_acc)


# Predictions

y_pred_prob = best_cnn.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_prob, axis=1)


# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# Find Two Most Confused Classes

cm_without_diagonal = cm.copy()
np.fill_diagonal(cm_without_diagonal, 0)

confused_pairs = []

for i in range(10):
    for j in range(i + 1, 10):
        total_confusion = cm_without_diagonal[i, j] + cm_without_diagonal[j, i]

        confused_pairs.append((total_confusion, i, j))

confused_pairs.sort(reverse=True)

print("\nTop Two Confused Class Pairs:")

for count, i, j in confused_pairs[:2]:
    print(class_names[i], "and", class_names[j], "Confusions:", count)


# Save 12 Misclassified Images

misclassified = np.where(y_pred != y_test)[0]

selected_images = misclassified[:12]

plt.figure(figsize=(12, 8))

for i, index in enumerate(selected_images):
    plt.subplot(3, 4, i + 1)

    plt.imshow(X_test[index].squeeze(), cmap="gray")

    true_label = class_names[y_test[index]]
    predicted_label = class_names[y_pred[index]]

    plt.title(f"True: {true_label}\nPred: {predicted_label}", fontsize=9)

    plt.axis("off")

plt.tight_layout()
plt.savefig("fashion_errors.png", dpi=300)
plt.show()
