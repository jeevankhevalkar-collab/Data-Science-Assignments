import cv2  # noqa: I001
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# =====================================
# FOLDER PATH
# =====================================

folder = os.path.dirname(os.path.abspath(__file__))


def load_image(filename):
    path = os.path.join(folder, filename)
    img = cv2.imread(path)

    if img is None:
        raise FileNotFoundError(filename + " not found!")

    return img


# =====================================
# TASK 3: LOAD AND RESIZE IMAGE
# =====================================

img = load_image("notebook_page.jpg")

height, width = img.shape[:2]

new_width = 800
new_height = int(height * new_width / width)

resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)

# Convert to grayscale
clean = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

cv2.imwrite(os.path.join(folder, "page_clean.png"), clean)

print("Clean Image Shape:", clean.shape)


# =====================================
# ADD GAUSSIAN NOISE
# =====================================

np.random.seed(42)

noise = np.random.normal(0, 25, clean.shape)

noisy = clean.astype(float) + noise

noisy = np.clip(noisy, 0, 255).astype(np.uint8)

cv2.imwrite(os.path.join(folder, "page_noisy.png"), noisy)

print("Noisy Image Shape:", noisy.shape)

print("Original PSNR:", cv2.PSNR(clean, noisy))


# =====================================
# TASK 4: DENOISING COMPARISON
# =====================================

# Average Blur
blur = cv2.blur(noisy, (5, 5))

# Gaussian Blur
gaussian = cv2.GaussianBlur(noisy, (5, 5), sigmaX=0)

# Median Blur
median = cv2.medianBlur(noisy, 5)

filters = {"Average Blur": blur, "Gaussian Blur": gaussian, "Median Blur": median}

results = []

for name, filtered in filters.items():
    psnr = cv2.PSNR(clean, filtered)

    results.append({"Filter": name, "PSNR": psnr})

# Sort highest PSNR first
df = pd.DataFrame(results)

df = df.sort_values(by="PSNR", ascending=False)

print("\nDenoising PSNR Results:")
print(df.to_string(index=False))

# Find best filter
best_filter_name = df.iloc[0]["Filter"]

best_image = filters[best_filter_name]

print("\nBest Denoising Filter:", best_filter_name)


# Save comparison figure
plt.figure(figsize=(14, 5))

images = [
    ("Original Clean", clean),
    ("Noisy", noisy),
    ("Average Blur", blur),
    ("Gaussian Blur", gaussian),
    ("Median Blur", median),
]

for i, (title, image) in enumerate(images):
    plt.subplot(1, 5, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title(title)
    plt.axis("off")

plt.tight_layout()

plt.savefig(os.path.join(folder, "denoise_compare.png"))

plt.show()


# =====================================
# TASK 1: CANNY EDGE DETECTION
# =====================================

# Blur best denoised image before Canny
blurred = cv2.GaussianBlur(best_image, (5, 5), 0)

thresholds = [(50, 100), (100, 200), (150, 250)]

plt.figure(figsize=(12, 4))

for i, (low, high) in enumerate(thresholds):
    edges = cv2.Canny(blurred, low, high)

    edge_pixels = np.count_nonzero(edges)

    plt.subplot(1, 3, i + 1)

    plt.imshow(edges, cmap="gray")

    plt.title(f"{low}-{high}\nEdges: {edge_pixels}")

    plt.axis("off")

plt.tight_layout()

plt.savefig(os.path.join(folder, "canny_thresholds.png"))

plt.show()


# =====================================
# TASK 2: EDGE DENSITY FUNCTION
# =====================================


def edge_density(path, low, high):

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(path + " not found!")

    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    edges = cv2.Canny(blurred, low, high)

    total_pixels = edges.size

    edge_pixels = np.count_nonzero(edges)

    percentage = (edge_pixels / total_pixels) * 100

    return percentage


# Three different photos
photo_files = ["wall.jpg", "desk.jpg", "shelf.jpg"]

edge_results = []

for filename in photo_files:
    path = os.path.join(folder, filename)

    density = edge_density(path, 100, 200)

    edge_results.append({"filename": filename, "edge_density_percent": density})

# Save CSV
edge_df = pd.DataFrame(edge_results)

edge_df.to_csv(os.path.join(folder, "edge_report.csv"), index=False)

print("\nEdge Density Report:")
print(edge_df.to_string(index=False))


# =====================================
# FINAL OUTPUT
# =====================================

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
