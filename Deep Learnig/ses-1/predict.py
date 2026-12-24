
import numpy as np  # noqa: I001
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "late_neuron.json", "r") as f:
    model = json.load(f)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def predict_late(distance_km, items_count, rain, prep_minutes):

    features = np.array([
        distance_km,
        items_count,
        rain,
        prep_minutes
    ])

    mean = np.array(model["mean"])
    std = np.array(model["std"])

    weights = np.array(model["weights"])
    bias = model["bias"]

    scaled_features = (features - mean) / std

    probability = sigmoid(
        np.dot(scaled_features, weights) + bias
    )

    if probability >= 0.5:
        return "Late"
    else:
        return "On time"


# Test 3 Orders
print("Order 1:", predict_late(10, 4, 1, 35))
print("Order 2:", predict_late(2, 2, 0, 15))
print("Order 3:", predict_late(6, 3, 1, 25))
