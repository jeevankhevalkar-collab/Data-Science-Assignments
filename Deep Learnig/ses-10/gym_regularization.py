
import numpy as np  # noqa: I001
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf  # noqa: F401

from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score


# ==========================================
# TASK 1: Generate Gym Dataset
# ==========================================

np.random.seed(42)
keras.utils.set_random_seed(42)

n = 800

df = pd.DataFrame({
    "months_member": np.random.randint(1, 49, n),
    "visits_per_week": np.random.randint(0, 8, n),
    "avg_session_min": np.random.randint(15, 121, n),
    "personal_trainer": np.random.randint(0, 2, n),
    "fee_inr": np.random.randint(500, 5001, n)
})

# 15 noise columns
for i in range(1, 16):
    df[f"noise_{i:02d}"] = np.random.normal(0, 1, n)

# Churn depends only on 5 real columns
score = (
    -0.055 * df["months_member"]
    -0.45 * df["visits_per_week"]
    -0.008 * df["avg_session_min"]
    -0.65 * df["personal_trainer"]
    +0.00015 * df["fee_inr"]
    + np.random.normal(0, 1.0, n)
)

probability = 1 / (1 + np.exp(-score))

# Choose threshold to keep churn rate between 25% and 40%
threshold = np.quantile(probability, 0.68)
df["churned"] = (probability >= threshold).astype(int)

print("Churn rate:", df["churned"].mean())

df.to_csv("gym_churn.csv", index=False)


# ==========================================
# Split Dataset: 70 / 15 / 15
# ==========================================

X = df.drop("churned", axis=1)
y = df["churned"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

# Standardization using training data only
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# ==========================================
# Model Building Function
# ==========================================

def build_model(regularizer=None, dropout=False, batch_norm=False):

    model = keras.Sequential()
    model.add(layers.Input(shape=(X_train.shape[1],)))

    for _ in range(2):

        if batch_norm:
            model.add(layers.Dense(
                128,
                kernel_regularizer=regularizer
            ))
            model.add(layers.BatchNormalization())
            model.add(layers.Activation("relu"))

        else:
            model.add(layers.Dense(
                128,
                activation="relu",
                kernel_regularizer=regularizer
            ))

        if dropout:
            model.add(layers.Dropout(0.3))

    model.add(layers.Dense(1, activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================
# TASK 2 & 3: Train Five Models
# ==========================================

results = []
histories = {}

experiments = [
    ("No Regularization", None, False, False),
    ("L2 Regularization", keras.regularizers.l2(0.01), False, False),
    ("L1 Regularization", keras.regularizers.l1(0.001), False, False),
    ("Dropout", None, True, False),
    ("Batch Normalization", None, False, True)
]

for name, regularizer, dropout, batch_norm in experiments:

    print("\nTraining:", name)

    keras.utils.set_random_seed(42)

    model = build_model(
        regularizer=regularizer,
        dropout=dropout,
        batch_norm=batch_norm
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=32,
        verbose=0
    )

    histories[name] = history

    results.append({
        "model": name,
        "train_loss": history.history["loss"][-1],
        "val_loss": history.history["val_loss"][-1]
    })

    print("Train Loss:", history.history["loss"][-1])
    print("Validation Loss:", history.history["val_loss"][-1])


# Save five model results
results_df = pd.DataFrame(results)
results_df.to_csv("regularizer_results.csv", index=False)


# ==========================================
# TASK 3: Validation Loss Comparison
# ==========================================

plt.figure(figsize=(12, 7))

for name, history in histories.items():
    plt.plot(
        history.history["val_loss"],
        label=name
    )

plt.title("Validation Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("val_loss_comparison.png")
plt.show()


# ==========================================
# TASK 4: Final Model
# ==========================================

keras.utils.set_random_seed(42)

final_model = build_model(
    regularizer=keras.regularizers.l2(0.001),
    dropout=True,
    batch_norm=True
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

final_history = final_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)

# Best stopped epoch
stopped_epoch = len(final_history.history["loss"])

# Test predictions
y_pred_prob = final_model.predict(X_test)
y_pred = (y_pred_prob >= 0.5).astype(int).ravel()

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)

final_metrics = pd.DataFrame([{
    "stopped_epoch": stopped_epoch,
    "test_accuracy": accuracy,
    "test_precision": precision,
    "test_recall": recall
}])

final_metrics.to_csv("gym_final_metrics.csv", index=False)

print("\nFinal Model Results")
print(final_metrics)

print("\nAll files generated successfully!")
