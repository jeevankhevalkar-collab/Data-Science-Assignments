
import numpy as np  # noqa: I001
import math


def leaky_relu(x, alpha=0.01):
    x = np.array(x)
    return np.where(x > 0, x, alpha * x)


def prelu(x, a):
    x = np.array(x)
    return np.where(x > 0, x, a * x)


def softmax(z):
    z = np.array(z)
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def hard_sigmoid(x):
    return np.maximum(0, np.minimum(1, 0.2 * np.array(x) + 0.5))


def gelu(x):
    x = np.array(x)
    erf_func = np.vectorize(math.erf)
    return 0.5 * x * (1 + erf_func(x / np.sqrt(2)))
