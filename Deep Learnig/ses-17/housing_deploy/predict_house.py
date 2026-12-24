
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
