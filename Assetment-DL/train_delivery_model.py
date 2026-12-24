"""Create a small synthetic regression dataset and save delivery_model.pkl."""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(42)
n = 1000
distance = rng.uniform(1, 50, n)
order_value = rng.uniform(100, 2000, n)
time_of_day = rng.integers(0, 4, n)
noise = rng.normal(0, 3, n)
delivery_time = 15 + distance * 1.15 - order_value * 0.002 + time_of_day * 2.5 + noise
delivery_time = np.maximum(delivery_time, 5)

X = pd.DataFrame({
    "distance_km": distance,
    "order_value_rs": order_value,
    "time_of_day": time_of_day
})
model = RandomForestRegressor(n_estimators=120, random_state=42)
model.fit(X, delivery_time)
joblib.dump(model, "delivery_model.pkl")
print("Saved delivery_model.pkl successfully.")
