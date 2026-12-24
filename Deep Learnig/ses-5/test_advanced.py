
import numpy as np  # noqa: I001

from advanced_activations import (
    leaky_relu,
    prelu,
    softmax,
    hard_sigmoid,
    gelu
)

# Softmax test
result = softmax(np.array([[1000, 1001, 1002]]))

assert not np.isnan(result).any()
assert np.allclose(result.sum(), 1)

# Leaky ReLU test
assert np.isclose(leaky_relu(-10), -0.1)

# Other activation tests
assert prelu(-10, 0.2) == -2
assert hard_sigmoid(0) == 0.5
assert np.isclose(gelu(0), 0)

print("All advanced activation tests passed!")
