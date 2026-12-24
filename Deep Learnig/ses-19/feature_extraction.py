import numpy as np  # type: ignore # noqa: I001
import matplotlib.pyplot as plt # type: ignore
import pandas as pd # type: ignore
from scipy.signal import correlate2d # type: ignore
import math  # noqa: F401

# =====================================================
# QUESTION 1: CREATE SHOP SIGNBOARD
# =====================================================

signboard = np.full((28, 28), 0.2, dtype=float)

# Rectangle
signboard[6:22, 4:24] = 1.0

# Diagonal stripe of width 2
for i in range(16):
    row = 6 + i
    col = 4 + i

    if col < 24:
        signboard[row, col] = 0.0

    if col + 1 < 24:
        signboard[row, col + 1] = 0.0

# Save array
np.save("signboard.npy", signboard)

# Save picture
plt.figure(figsize=(5, 5))
plt.imshow(signboard, cmap="gray", vmin=0, vmax=1)
plt.title("Shop Signboard")
plt.axis("off")
plt.savefig("signboard.png", dpi=300, bbox_inches="tight")
plt.show()


# =====================================================
# QUESTION 2: CREATE NUMPY CONV2D FUNCTION
# =====================================================

def conv2d(image, kernel, stride=1, padding=0):

    image = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)

    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("Image and kernel must be 2D arrays.")

    if stride < 1 or padding < 0:
        raise ValueError("Stride must be >= 1 and padding >= 0.")

    h, w = image.shape
    kh, kw = kernel.shape

    # Zero padding
    padded_image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant",
        constant_values=0
    )

    # Output dimensions
    out_h = (h + 2 * padding - kh) // stride + 1
    out_w = (w + 2 * padding - kw) // stride + 1

    if out_h <= 0 or out_w <= 0:
        raise ValueError("Kernel is larger than padded image.")

    output = np.zeros((out_h, out_w))

    # Convolution (cross-correlation convention)
    for i in range(out_h):
        for j in range(out_w):

            row = i * stride
            col = j * stride

            patch = padded_image[
                row:row + kh,
                col:col + kw
            ]

            output[i, j] = np.sum(patch * kernel)

    return output


# Hand-calculated 5x5 test
test_image = np.arange(1, 26).reshape(5, 5)

test_kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

# Expected result calculated by hand
expected_output = np.array([
    [-6, -6, -6],
    [-6, -6, -6],
    [-6, -6, -6]
])

test_output = conv2d(test_image, test_kernel)

print("Manual Test Output:")
print(test_output)

assert np.allclose(test_output, expected_output)

print("Manual calculation test passed!")

# Load signboard
loaded_signboard = np.load("signboard.npy")

# Compare with scipy
numpy_output = conv2d(loaded_signboard, test_kernel)

scipy_output = correlate2d(
    loaded_signboard,
    test_kernel,
    mode="valid"
)

assert np.allclose(numpy_output, scipy_output)

print("Scipy comparison test passed!")

# Output shape formula test
for stride in [1, 2, 3]:
    for padding in [0, 1, 2]:

        result = conv2d(
            loaded_signboard,
            test_kernel,
            stride=stride,
            padding=padding
        )

        expected_h = (
            (28 + 2 * padding - 3) // stride
        ) + 1

        expected_w = (
            (28 + 2 * padding - 3) // stride
        ) + 1

        assert result.shape == (expected_h, expected_w)

print("Output shape formula test passed!")


# =====================================================
# QUESTION 3: FOUR KERNELS AND ACTIVATION MAPS
# =====================================================

vertical_sobel = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

horizontal_sobel = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1]
])

box_blur = np.ones((3, 3)) / 9

sharpen = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])

kernels = [
    ("Vertical Sobel", vertical_sobel),
    ("Horizontal Sobel", horizontal_sobel),
    ("Box Blur", box_blur),
    ("Sharpen", sharpen)
]

fig, axes = plt.subplots(2, 4, figsize=(14, 7))

for col, (name, kernel) in enumerate(kernels):

    # Kernel heatmap
    axes[0, col].imshow(kernel, cmap="coolwarm")
    axes[0, col].set_title(name)
    axes[0, col].axis("off")

    # Apply kernel
    result = conv2d(loaded_signboard, kernel)

    # ReLU activation
    activation = np.maximum(0, result)

    axes[1, col].imshow(activation, cmap="gray")
    axes[1, col].set_title(name + " Activation")
    axes[1, col].axis("off")

plt.tight_layout()
plt.savefig("activation_maps.png", dpi=300, bbox_inches="tight")
plt.show()


# =====================================================
# QUESTION 4: STRIDE AND PADDING SHAPE COMPARISON
# =====================================================

shape_results = []

for stride in [1, 2, 3]:
    for padding in [0, 1, 2]:

        output = conv2d(
            loaded_signboard,
            vertical_sobel,
            stride=stride,
            padding=padding
        )

        output_h, output_w = output.shape

        # Share of output values equal to zero
        zero_share = np.mean(output == 0)

        shape_results.append({
            "Stride": stride,
            "Padding": padding,
            "Output Height": output_h,
            "Output Width": output_w,
            "Zero Share": zero_share
        })

# Create DataFrame
shape_df = pd.DataFrame(shape_results)

print("\nStride and Padding Results:")
print(shape_df)

# Save CSV
shape_df.to_csv(
    "stride_padding_shapes.csv",
    index=False
)
