"""Loss functions implemented with NumPy."""

import numpy as np


def mse(y_true, y_pred):
    """Mean squared error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    """Mean absolute error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def binary_cross_entropy(y_true, y_prob):
    """Binary cross-entropy for targets in {0, 1}."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    eps = 1e-12
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(
        y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)
    ))


def categorical_cross_entropy(y_true, y_prob):
    """
    Categorical cross-entropy.
    y_true may be class labels or one-hot encoded targets.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    eps = 1e-12
    y_prob = np.clip(y_prob, eps, 1 - eps)

    y_true = np.asarray(y_true)
    if y_true.ndim == 1:
        one_hot = np.eye(y_prob.shape[1])[y_true.astype(int)]
    else:
        one_hot = y_true.astype(float)

    return float(-np.mean(np.sum(one_hot * np.log(y_prob), axis=1)))
