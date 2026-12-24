import numpy as np  # noqa: I001
import pandas as pd
import tensorflow as tf  # noqa: F401
import json
import joblib
import os

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from tensorflow.keras.models import Sequential, load_model, model_from_json # type: ignore
from tensorflow.keras.layers import Dense# type: ignore
from tensorflow.keras.optimizers import Adam# type: ignore
from tensorflow.keras.callbacks import ModelCheckpoint# type: ignore

# ==========================================
# 1. LOAD DATA AND PREPROCESSING
# ==========================================

data = fetch_california_housing()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X = X.sample(n=8000, random_state=42)
y = y[X.index]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

scaler = StandardScaler()

X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# ==========================================
# 2. LOAD BEST HYPERPARAMETERS
# ==========================================

with open("best_hparams.json", "r") as f:
    best_hp = json.load(f)

units = int(best_hp["units"])
learning_rate = float(best_hp["learning_rate"])
initializer = best_hp["initializer"]

print("Best Hyperparameters:", best_hp)


def build_housing_model():
    model = Sequential(
        [
            Dense(
                units,
                activation="relu",
                kernel_initializer=initializer,
                input_shape=(X_train_s.shape[1],),
            ),
            Dense(units, activation="relu", kernel_initializer=initializer),
            Dense(1, activation="linear"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate), loss="mse", metrics=["mae"]
    )

    return model


# ==========================================
# 3. TRAIN AND SAVE MODEL
# ==========================================

model = build_housing_model()

model.fit(
    X_train_s,
    y_train,
    validation_data=(X_val_s, y_val),
    epochs=30,
    batch_size=64,
    verbose=1,
)

model.save("housing_model.keras")
model.save("housing_model.h5")

print("\nKeras model saved successfully.")

# Reload Keras model
loaded_model = load_model("housing_model.keras")

original_pred = model.predict(X_test_s, verbose=0)
loaded_pred = loaded_model.predict(X_test_s, verbose=0)

print(
    "Keras Reload Prediction Match:", np.allclose(original_pred, loaded_pred, atol=1e-5)
)

# ==========================================
# 4. SAVE JSON ARCHITECTURE AND WEIGHTS
# ==========================================

with open("housing_arch.json", "w") as f:
    f.write(model.to_json())

model.save_weights("housing.weights.h5")

with open("housing_arch.json", "r") as f:
    architecture = f.read()

json_model = model_from_json(architecture)

json_model.compile(
    optimizer=Adam(learning_rate=learning_rate), loss="mse", metrics=["mae"]
)

json_model.load_weights("housing.weights.h5")

json_pred = json_model.predict(X_test_s, verbose=0)

print(
    "JSON Weights Prediction Match:", np.allclose(original_pred, json_pred, atol=1e-5)
)

# ==========================================
# 5. MODEL CHECKPOINT
# ==========================================

checkpoint_model = build_housing_model()

checkpoint = ModelCheckpoint(
    "best_housing.keras", monitor="val_loss", save_best_only=True, mode="min", verbose=1
)

checkpoint_model.fit(
    X_train_s,
    y_train,
    validation_data=(X_val_s, y_val),
    epochs=40,
    batch_size=64,
    callbacks=[checkpoint],
    verbose=1,
)

best_checkpoint = load_model("best_housing.keras")

checkpoint_pred = best_checkpoint.predict(X_test_s, verbose=0)
last_pred = checkpoint_model.predict(X_test_s, verbose=0)

checkpoint_mae = mean_absolute_error(y_test, checkpoint_pred)
last_mae = mean_absolute_error(y_test, last_pred)

print("\nCheckpoint Test MAE:", checkpoint_mae)
print("Last Epoch Test MAE:", last_mae)

pd.DataFrame(
    {"Model": ["Best Checkpoint", "Last Epoch"], "Test_MAE": [checkpoint_mae, last_mae]}
).to_csv("checkpoint_vs_last.csv", index=False)

# ==========================================
# 6. DEPLOYMENT FOLDER
# ==========================================

os.makedirs("housing_deploy", exist_ok=True)

best_checkpoint.save("housing_deploy/best_housing.keras")
joblib.dump(scaler, "housing_deploy/housing_scaler.joblib")

predict_code = """
import sys
import numpy as np
import joblib
from tensorflow.keras.models import load_model

if len(sys.argv) != 9:
    print("Please provide exactly 8 input values.")
    sys.exit(1)

features = np.array(
    [float(x) for x in sys.argv[1:]]
).reshape(1, -1)

scaler = joblib.load("housing_scaler.joblib")
model = load_model("best_housing.keras")

features_scaled = scaler.transform(features)

prediction = model.predict(features_scaled, verbose=0)

print("Predicted House Value:", round(float(prediction[0][0]), 4))
"""

with open("housing_deploy/predict_house.py", "w") as f:
    f.write(predict_code)

print("\nAll model files saved successfully!")
print("Deployment folder created successfully!")
