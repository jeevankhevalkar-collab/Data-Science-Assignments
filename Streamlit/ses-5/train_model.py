import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

np.random.seed(42)

n = 1000
df = pd.DataFrame({
    "age_years": np.random.randint(1, 13, n),
    "km_driven": np.random.randint(2000, 90001, n),
    "engine_cc": np.random.randint(100, 351, n),
    "owners": np.random.randint(1, 4, n),
})

noise = np.random.normal(0, 4000, n)
df["price_inr"] = (
    90000
    + 280 * df["engine_cc"]
    - 4500 * df["age_years"]
    - 0.35 * df["km_driven"]
    - 3000 * (df["owners"] - 1)
    + noise
)

FEATURES = ["age_years", "km_driven", "engine_cc", "owners"]
X = df[FEATURES]
y = df["price_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=8,
    random_state=42
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, predictions):,.2f}")
print(f"R2: {r2_score(y_test, predictions):.4f}")

joblib.dump(model, "two_wheeler_model.pkl")
print("Saved model: two_wheeler_model.pkl")
