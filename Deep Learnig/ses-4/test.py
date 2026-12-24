
import numpy as np  # noqa: I001

from activations import (
    sigmoid,
    sigmoid_derivative,
    tanh_fn,
    tanh_derivative,
    relu,
    relu_derivative
)

points = [-3, -1.5, -0.5, 0.5, 1, 2, 3]

h = 1e-5
tolerance = 1e-6

functions = [
    ("Sigmoid", sigmoid, sigmoid_derivative),
    ("Tanh", tanh_fn, tanh_derivative),
    ("ReLU", relu, relu_derivative)
]

for name, function, derivative in functions:

    print(f"\nTesting {name} Derivative")

    for x in points:

        numerical = (
            function(x + h) - function(x - h)
        ) / (2 * h)

        analytical = derivative(x)

        assert abs(numerical - analytical) < tolerance, (
            f"{name} failed at x={x}: "
            f"Numerical={numerical}, Analytical={analytical}"
        )

        print(
            f"x={x}: Numerical={numerical:.6f}, "
            f"Analytical={analytical:.6f} - PASS"
        )

print("\nAll Derivative Tests Passed!")
