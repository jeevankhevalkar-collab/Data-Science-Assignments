
import os  # noqa: I001
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf  # noqa: F401

from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


# ==================================================
# TASK 1: LOAD NBFC DATASET
# ==================================================

np.random.seed(42)
keras.utils.set_random_seed(42)

if os.path.exists("nbfc_loans.csv"):

    df = pd.read_csv("nbfc_loans.csv")
    print("Existing nbfc_loans.csv loaded.")

else:

    print("CSV not found. Generating 1500 loan applications.")

    n = 1500

    df = pd.DataFrame({
        "age": np.random.randint(21, 61, n),
        "monthly_income_inr": np.random.randint(15000, 150001, n),
        "loan_amount_inr": np.random.randint(50000, 1500001, n),
        "tenure_months": np.random.randint(12, 61, n),
        "credit_score": np.random.randint(300, 901, n),
        "existing_emis": np.random.randint(0, 6, n)
    })

    risk_score = (
        -1.0
        + 0.000002 * (df["loan_amount_inr"] - 500000)
        - 0.000015 * (df["monthly_income_inr"] - 75000)
        - 0.006 * (df["credit_score"] - 600)
        + 0.35 * df["existing_emis"]
        - 0.012 * (df["age"] - 40)
        + 0.008 * (df["tenure_months"] - 36)
        + np.random.normal(0, 0.8, n)
    )

    probability = 1 / (1 + np.exp(-risk_score))
    threshold = np.quantile(probability, 0.78)

    df["defaulted"] = (
        probability >= threshold
    ).astype(int)

    df.to_csv("nbfc_loans.csv", index=False)


# ==================================================
# TRAIN / VALIDATION / TEST SPLIT
# ==================================================

X = df.drop("defaulted", axis=1)
y = df["defaulted"].astype(int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

# Standardization using training rows only
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

y_train = y_train.to_numpy()
y_val = y_val.to_numpy()
y_test = y_test.to_numpy()

print("\nTrain Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Test Shape:", X_test.shape)


# ==================================================
# MODEL BUILDING FUNCTION
# ==================================================

def build_model():

    model = keras.Sequential([
        keras.Input(shape=(X_train.shape[1],)),
        layers.Dense(256, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy"
    )

    return model


# ==================================================
# TASK 1: OVERSIZED MODEL - 150 EPOCHS
# ==================================================

keras.utils.set_random_seed(42)

plain_model = build_model()

plain_history = plain_model.fit(
    X_train,
    y_train,
    epochs=150,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=1
)

# Lowest validation loss
best_epoch = (
    np.argmin(plain_history.history["val_loss"]) + 1
)

best_val_loss = min(
    plain_history.history["val_loss"]
)

# Final training and validation losses
final_train_loss = plain_history.history["loss"][-1]
final_val_loss = plain_history.history["val_loss"][-1]

final_gap = final_val_loss - final_train_loss

print("\nOversized Model Results")
print("Best Validation Epoch:", best_epoch)
print("Best Validation Loss:", best_val_loss)
print("Final Training Loss:", final_train_loss)
print("Final Validation Loss:", final_val_loss)
print("Final Validation-Training Gap:", final_gap)


# Plot training and validation loss
plt.figure(figsize=(10, 6))

plt.plot(
    plain_history.history["loss"],
    label="Training Loss"
)

plt.plot(
    plain_history.history["val_loss"],
    label="Validation Loss"
)

plt.title("NBFC Overfitting Curves")
plt.xlabel("Epochs")
plt.ylabel("Binary Crossentropy Loss")
plt.legend()
plt.grid(True)

plt.savefig("overfit_curves.png")
plt.show()


# ==================================================
# TASK 2: EARLY STOPPING
# ==================================================

keras.utils.set_random_seed(42)

early_model = build_model()

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

early_history = early_model.fit(
    X_train,
    y_train,
    epochs=150,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping],
    verbose=1
)

# Actual epochs executed
stopped_epoch = len(
    early_history.history["loss"]
)

# Epoch with best validation loss
early_best_epoch = (
    np.argmin(early_history.history["val_loss"]) + 1
)

early_best_val_loss = min(
    early_history.history["val_loss"]
)

# Epochs saved compared with full run
epochs_saved = 150 - stopped_epoch

print("\nEarly Stopping Results")
print("Epochs Actually Run:", stopped_epoch)
print("Best Epoch:", early_best_epoch)
print("Epochs Saved:", epochs_saved)
print("Best Validation Loss:", early_best_val_loss)


# Save comparison
comparison = pd.DataFrame([
    {
        "model": "Plain 150 Epochs",
        "stopped_epoch": 150,
        "epochs_saved": 0,
        "best_val_loss": best_val_loss
    },
    {
        "model": "Early Stopping",
        "stopped_epoch": stopped_epoch,
        "epochs_saved": epochs_saved,
        "best_val_loss": early_best_val_loss
    }
])

comparison.to_csv(
    "earlystop_comparison.csv",
    index=False
)

print("\nEarly Stopping Comparison:")
print(comparison)


# ==================================================
# TASK 3: TRAIN MODEL WITH FOUR METRICS
# ==================================================

keras.utils.set_random_seed(42)

metrics_model = build_model()

metrics_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.AUC(name="auc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall")
    ]
)

metric_early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

metric_history = metrics_model.fit(
    X_train,
    y_train,
    epochs=150,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[metric_early_stopping],
    verbose=1
)

print(
    "\nMetric Model Epochs:",
    len(metric_history.history["loss"])
)


# Test evaluation
test_results = metrics_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

# Loss first, followed by compiled metrics
test_loss = test_results[0]
test_accuracy = test_results[1]
test_auc = test_results[2]
test_precision = test_results[3]
test_recall = test_results[4]

print("\nTest Metrics")
print("Loss:", test_loss)
print("Accuracy:", test_accuracy)
print("AUC:", test_auc)
print("Precision:", test_precision)
print("Recall:", test_recall)


# Save metrics
metrics_df = pd.DataFrame([{
    "test_loss": test_loss,
    "test_accuracy": test_accuracy,
    "test_auc": test_auc,
    "test_precision": test_precision,
    "test_recall": test_recall
}])

metrics_df.to_csv(
    "nbfc_dl_metrics.csv",
    index=False
)


# ==================================================
# TASK 4: THRESHOLD SWEEP
# ==================================================

# Validation probabilities
val_probabilities = metrics_model.predict(
    X_val,
    verbose=0
).ravel()

thresholds = np.arange(0.1, 1.0, 0.1)

threshold_results = []

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    threshold_results.append({
        "threshold": round(threshold, 1),
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })


threshold_df = pd.DataFrame(threshold_results)

print("\nThreshold Comparison:")
print(threshold_df)


# Best threshold based on validation F1
best_index = threshold_df["f1_score"].idxmax()

best_threshold = threshold_df.loc[
    best_index,
    "threshold"
]

best_f1 = threshold_df.loc[
    best_index,
    "f1_score"
]

print("\nBest Threshold:", best_threshold)
print("Best Validation F1:", best_f1)


# Plot precision, recall and F1
plt.figure(figsize=(10, 6))

plt.plot(
    threshold_df["threshold"],
    threshold_df["precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    threshold_df["threshold"],
    threshold_df["recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    threshold_df["threshold"],
    threshold_df["f1_score"],
    marker="o",
    label="F1 Score"
)

plt.title("Classification Threshold Comparison")
plt.xlabel("Decision Threshold")
plt.ylabel("Score")
plt.xticks(thresholds)
plt.legend()
plt.grid(True)

plt.savefig("threshold_sweep.png")
plt.show()


# ==================================================
# FINAL TEST PRECISION AND RECALL
# ==================================================

test_probabilities = metrics_model.predict(
    X_test,
    verbose=0
).ravel()

# Apply selected validation threshold
test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

final_test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

final_test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

print("\nFinal Threshold-Based Test Results")
print("Selected Threshold:", best_threshold)
print("Test Precision:", final_test_precision)
print("Test Recall:", final_test_recall)

print("\nAll Tasks Completed Successfully!")
