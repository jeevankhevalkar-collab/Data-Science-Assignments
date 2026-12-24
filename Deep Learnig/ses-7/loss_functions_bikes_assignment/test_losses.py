"""Unit checks for custom loss functions against scikit-learn."""

import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    log_loss
)

from losses import (
    mse,
    mae,
    binary_cross_entropy,
    categorical_cross_entropy
)


def run_tests():
    rng = np.random.default_rng(42)

    # Regression checks: 50 made-up predictions.
    y_reg = rng.normal(50000, 12000, 50)
    pred_reg = y_reg + rng.normal(0, 5000, 50)

    assert abs(mse(y_reg, pred_reg) -
               mean_squared_error(y_reg, pred_reg)) < 1e-6
    assert abs(mae(y_reg, pred_reg) -
               mean_absolute_error(y_reg, pred_reg)) < 1e-6

    # Binary cross-entropy check: 50 rows.
    y_binary = rng.integers(0, 2, 50)
    p_binary = rng.uniform(0.01, 0.99, 50)
    assert abs(binary_cross_entropy(y_binary, p_binary) -
               log_loss(y_binary, np.column_stack([1 - p_binary, p_binary]),
                        labels=[0, 1])) < 1e-6

    # Three-class categorical cross-entropy check: 50 rows.
    y_multi = rng.integers(0, 3, 50)
    p_multi = rng.uniform(0.05, 1.0, (50, 3))
    p_multi = p_multi / p_multi.sum(axis=1, keepdims=True)

    assert abs(categorical_cross_entropy(y_multi, p_multi) -
               log_loss(y_multi, p_multi, labels=[0, 1, 2])) < 1e-6

    # Also verify one-hot target input.
    y_one_hot = np.eye(3)[y_multi]
    assert abs(categorical_cross_entropy(y_one_hot, p_multi) -
               log_loss(y_multi, p_multi, labels=[0, 1, 2])) < 1e-6

    print("All loss-function tests passed!")


if __name__ == "__main__":
    run_tests()
