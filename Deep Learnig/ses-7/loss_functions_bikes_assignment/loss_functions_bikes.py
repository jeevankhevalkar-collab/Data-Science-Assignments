"""
Loss Functions - Used Two-Wheeler Listings (Ahmedabad)

Run:
    python loss_functions_bikes.py

Creates:
    bike_listings.csv
    outlier_losses.csv
    dummy_loss_table.csv

Requires:
    numpy, pandas
"""

import numpy as np
import pandas as pd

from losses import (
    mse,
    mae,
    binary_cross_entropy,
    categorical_cross_entropy
)


# ---------------------------------------------------------
# 1. Generate 400 fictional used two-wheeler listings
# ---------------------------------------------------------
np.random.seed(42)

n_rows = 400
age_years = np.random.randint(1, 13, n_rows)
km_driven = np.random.uniform(2000, 90000, n_rows)
cc = np.random.randint(100, 351, n_rows)

noise = np.random.normal(0, 5000, n_rows)

price_inr = (
    90000
    + 400 * cc
    - 6000 * age_years
    - 0.4 * km_driven
    + noise
)

# Select 10 distinct listings and multiply their prices by 3.
outlier_indices = np.random.choice(n_rows, size=10, replace=False)
price_inr[outlier_indices] *= 3

# Create three price bands: 0, 1, 2.
price_band = pd.qcut(
    price_inr,
    q=3,
    labels=[0, 1, 2]
).astype(int)

# Sold within 30 days if price is below median, then flip 15% of rows.
sold_30d = (price_inr < np.median(price_inr)).astype(int)
flip_indices = np.random.choice(
    n_rows, size=int(0.15 * n_rows), replace=False
)
sold_30d[flip_indices] = 1 - sold_30d[flip_indices]

bike_df = pd.DataFrame({
    "age_years": age_years,
    "km_driven": km_driven,
    "cc": cc,
    "price_inr": price_inr,
    "price_band": price_band,
    "sold_30d": sold_30d
})

bike_df.to_csv("bike_listings.csv", index=False)
print("bike_listings.csv saved.")
print(bike_df.head())
print("\\nNumber of outliers:", len(outlier_indices))


# ---------------------------------------------------------
# 2. Loss functions are in losses.py; run test_losses.py
# ---------------------------------------------------------


# ---------------------------------------------------------
# 3. Predict median price and compare losses
# ---------------------------------------------------------
actual_price = bike_df["price_inr"].to_numpy()
median_prediction = np.full(n_rows, np.median(actual_price))

is_outlier = np.zeros(n_rows, dtype=bool)
is_outlier[outlier_indices] = True

all_mse = mse(actual_price, median_prediction)
all_rmse = np.sqrt(all_mse)
all_mae = mae(actual_price, median_prediction)

clean_actual = actual_price[~is_outlier]
clean_prediction = median_prediction[~is_outlier]

clean_mse = mse(clean_actual, clean_prediction)
clean_rmse = np.sqrt(clean_mse)
clean_mae = mae(clean_actual, clean_prediction)

comparison_df = pd.DataFrame([
    {
        "dataset": "All 400 listings",
        "listings": len(actual_price),
        "MSE": all_mse,
        "RMSE": all_rmse,
        "MAE": all_mae
    },
    {
        "dataset": "Without 10 outliers",
        "listings": len(clean_actual),
        "MSE": clean_mse,
        "RMSE": clean_rmse,
        "MAE": clean_mae
    }
])

comparison_df.to_csv("outlier_losses.csv", index=False)
print("\\noutlier_losses.csv saved:")
print(comparison_df)


# ---------------------------------------------------------
# 4. Dummy predictors: uniform, class-frequency prior, rule
# ---------------------------------------------------------
def make_dummy_probabilities(y_true, n_classes, seed=42):
    """Return probability arrays for the three dummy predictors."""
    y_true = np.asarray(y_true, dtype=int)
    n = len(y_true)

    # Predictor 1: uniform probabilities.
    uniform = np.full((n, n_classes), 1 / n_classes, dtype=float)

    # Predictor 2: class-frequency prior.
    frequencies = np.bincount(y_true, minlength=n_classes) / n
    prior = np.tile(frequencies, (n, 1))

    # Predictor 3: true class gets 0.8 on 70% of rows.
    # On the remaining 30%, a randomly selected wrong class gets 0.8.
    rng = np.random.default_rng(seed)
    confident_indices = rng.choice(
        n, size=int(0.70 * n), replace=False
    )
    confident_mask = np.zeros(n, dtype=bool)
    confident_mask[confident_indices] = True

    rule = np.zeros((n, n_classes), dtype=float)

    for row, true_class in enumerate(y_true):
        if confident_mask[row]:
            high_class = true_class
        else:
            wrong_classes = [
                class_id for class_id in range(n_classes)
                if class_id != true_class
            ]
            high_class = rng.choice(wrong_classes)

        rule[row, :] = 0.2 / (n_classes - 1)
        rule[row, high_class] = 0.8

    return uniform, prior, rule


# Binary cross-entropy for sold_30d.
y_sold = bike_df["sold_30d"].to_numpy()
binary_predictions = make_dummy_probabilities(y_sold, 2, seed=42)

# Categorical cross-entropy for price_band.
y_band = bike_df["price_band"].to_numpy()
categorical_predictions = make_dummy_probabilities(y_band, 3, seed=42)

predictor_names = ["Uniform guess", "Class-frequency prior", "70/30 rule"]
dummy_rows = []

for name, binary_prob, categorical_prob in zip(
    predictor_names, binary_predictions, categorical_predictions
):
    # BCE uses probability assigned to positive class (class 1).
    bce_value = binary_cross_entropy(y_sold, binary_prob[:, 1])

    # Categorical CE accepts integer labels or one-hot targets.
    cce_value = categorical_cross_entropy(y_band, categorical_prob)

    dummy_rows.append({
        "predictor": name,
        "binary_cross_entropy": bce_value,
        "categorical_cross_entropy": cce_value
    })

dummy_loss_df = pd.DataFrame(dummy_rows)
dummy_loss_df.to_csv("dummy_loss_table.csv", index=False)

print("\\ndummy_loss_table.csv saved:")
print(dummy_loss_df)

print("\\nAll tasks completed successfully.")
