
import numpy as np  # noqa: I001
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf  # noqa: F401

from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score
)


# ==========================================
# TASK 1: GENERATE NBFC LOAN DATASET
# ==========================================

np.random.seed(42)
keras.utils.set_random_seed(42)

n = 1500

df = pd.DataFrame({
    "age": np.random.randint(21, 61, n),
    "monthly_income_inr": np.random.randint(15000, 150001, n),
    "loan_amount_inr": np.random.randint(50000, 1500001, n),
    "tenure_months": np.random.randint(12, 61, n),
    "credit_score": np.random.randint(300, 901, n),
    "existing_emis": np.random.randint(0, 6, n)
})

# Logistic risk rule
income = df["monthly_income_inr"]
loan = df["loan_amount_inr"]
credit = df["credit_score"]
age = df["age"]
tenure = df["tenure_months"]
emis = df["existing_emis"]

risk_score = (
    -1.0
    + 0.000002 * (loan - 500000)
    - 0.000015 * (income - 75000)
    - 0.006 * (credit - 600)
    + 0.35 * emis
    - 0.012 * (age - 40)
    + 0.008 * (tenure - 36)
    + np.random.normal(0, 0.8, n)
)

probability = 1 / (1 + np.exp(-risk_score))

# Threshold to target approximately 22% defaults
threshold = np.quantile(probability, 0.78)

df["defaulted"] = (
    probability >= threshold
).astype(int)

default_rate = df["defaulted"].mean()

print("Default Rate:", default_rate)

assert 0.15 <= default_rate <= 0.30

df.to_csv("nbfc_loans.csv", index=False)

print("\nDataset saved successfully!")


# ==========================================
# TRAIN / VALIDATION / TEST SPLIT
# ==========================================

X = df.drop("defaulted", axis=1)
y = df["defaulted"]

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

# Standardization: training data only
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("\nTrain Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Test Shape:", X_test.shape)


# ==========================================
# ANN MODEL FUNCTION
# ==========================================

def build_ann():

    model = keras.Sequential([
        keras.Input(shape=(6,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================
# TASK 2: PLAIN ANN TRAINING
# NO CALLBACKS
# ==========================================

keras.utils.set_random_seed(42)

plain_model = build_ann()

plain_history = plain_model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=1
)

plain_best_val_loss = min(
    plain_history.history["val_loss"]
)

print("\nPlain Model Best Validation Loss:")
print(plain_best_val_loss)


# ==========================================
# PLOT LOSS AND ACCURACY CURVES
# ==========================================

plt.figure(figsize=(12, 5))

# Loss curve
plt.subplot(1, 2, 1)

plt.plot(
    plain_history.history["loss"],
    label="Training Loss"
)

plt.plot(
    plain_history.history["val_loss"],
    label="Validation Loss"
)

plt.title("NBFC ANN Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)


# Accuracy curve
plt.subplot(1, 2, 2)

plt.plot(
    plain_history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    plain_history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("NBFC ANN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("nbfc_curves.png")
plt.show()


# ==========================================
# TASK 3: CALLBACK TRAINING
# ==========================================

keras.utils.set_random_seed(42)

callback_model = build_ann()

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3
)

csv_logger = keras.callbacks.CSVLogger(
    "nbfc_training_log.csv"
)

callback_history = callback_model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[
        early_stopping,
        reduce_lr,
        csv_logger
    ],
    verbose=1
)

actual_epochs = len(
    callback_history.history["loss"]
)

callback_best_val_loss = min(
    callback_history.history["val_loss"]
)

print("\nCallback Training Results")
print("Epochs Actually Run:", actual_epochs)

print(
    "Plain Model Best Validation Loss:",
    plain_best_val_loss
)

print(
    "Callback Model Best Validation Loss:",
    callback_best_val_loss
)


# ==========================================
# TASK 4: TEST EVALUATION
# ==========================================

test_loss, test_accuracy = callback_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

# Prediction probabilities
y_probability = callback_model.predict(
    X_test,
    verbose=0
).ravel()

# Threshold = 0.5
y_pred = (y_probability >= 0.5).astype(int)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nFinal Test Results")

print("Test Loss:", test_loss)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

print("\nConfusion Matrix:")
print(cm)

print("\nConfusion Matrix Labels: [0, 1]")
print("0 = Not Defaulted")
print("1 = Defaulted")


# ==========================================
# SAVE TEST PREDICTIONS
# ==========================================

predictions_df = pd.DataFrame({
    "probability": y_probability,
    "predicted_label": y_pred,
    "actual_label": y_test.to_numpy()
})

predictions_df.to_csv(
    "nbfc_test_predictions.csv",
    index=False
)

print("\nTest predictions saved successfully!")

print("\nAll Tasks Completed Successfully!")
