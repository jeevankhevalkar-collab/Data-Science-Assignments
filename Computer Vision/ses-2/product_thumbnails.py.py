import cv2  # noqa: I001
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# =====================================
# STEP 1: LOAD AND SEPARATE IMAGES
# =====================================

folder = os.path.dirname(os.path.abspath(__file__))

img = cv2.imread(
    os.path.join(
        folder,
        r"D:\Deep Learning\python env\Assignment\Computer Vision\ses-2\combine.png",
    )
)

if img is None:
    raise FileNotFoundError("combine_items.png not found!")

print("Original image loaded:", img.shape)

# Crop three objects
tiffin = img[270:730, 25:510]
mug = img[240:720, 520:990]
book = img[230:820, 990:1536]

cv2.imwrite(os.path.join(folder, "item1.jpg"), tiffin)
cv2.imwrite(os.path.join(folder, "item2.jpg"), mug)
cv2.imwrite(os.path.join(folder, "item3.jpg"), book)

# =====================================
# TASK 1: RESIZE THUMBNAILS
# =====================================

filenames = ["item1.jpg", "item2.jpg", "item3.jpg"]

thumbnails = []
original_sizes = []

for filename in filenames:
    image = cv2.imread(os.path.join(folder, filename))

    if image is None:
        raise FileNotFoundError(filename + " not found!")

    original_height, original_width = image.shape[:2]

    original_sizes.append((original_width, original_height))

    new_width = 400
    new_height = int(original_height * (new_width / original_width))

    thumbnail = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    output_name = "thumb_" + filename

    cv2.imwrite(os.path.join(folder, output_name), thumbnail)

    thumbnails.append(thumbnail)

    print(output_name, "saved:", thumbnail.shape)

# =====================================
# TASK 2: INTERPOLATION COMPARISON
# =====================================

thumb = thumbnails[0]

small = cv2.resize(
    thumb,
    (100, int(thumb.shape[0] * 100 / thumb.shape[1])),
    interpolation=cv2.INTER_AREA,
)

methods = {
    "INTER_NEAREST": cv2.INTER_NEAREST,
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
}

results = []
resized_images = {}

for name, method in methods.items():
    enlarged = cv2.resize(small, (thumb.shape[1], thumb.shape[0]), interpolation=method)

    mse = np.mean((thumb.astype(float) - enlarged.astype(float)) ** 2)

    results.append({"Method": name, "MSE": mse})

    resized_images[name] = enlarged

mse_table = pd.DataFrame(results)

mse_table = mse_table.sort_values(by="MSE", ascending=True)

print("\nInterpolation MSE Results:")
print(mse_table.to_string(index=False))

# Side-by-side comparison

plt.figure(figsize=(14, 5))

plt.subplot(1, 4, 1)
plt.imshow(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))
plt.title("Original")
plt.axis("off")

for i, name in enumerate(methods.keys()):
    plt.subplot(1, 4, i + 2)

    plt.imshow(cv2.cvtColor(resized_images[name], cv2.COLOR_BGR2RGB))

    plt.title(name)
    plt.axis("off")

plt.tight_layout()

plt.savefig(os.path.join(folder, "interpolation_compare.png"))
plt.show()

# =====================================
# TASK 3: CHANNELS GRID
# =====================================

fig, axes = plt.subplots(3, 5, figsize=(16, 10))

for i, thumbnail in enumerate(thumbnails):
    rgb = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)

    b, g, r = cv2.split(thumbnail)

    images = [rgb, gray, r, g, b]

    titles = ["RGB", "Grayscale", "Red", "Green", "Blue"]

    for j in range(5):
        if j == 0:
            axes[i, j].imshow(images[j])
        else:
            axes[i, j].imshow(images[j], cmap="gray")

        axes[i, j].set_title(titles[j])
        axes[i, j].axis("off")

plt.tight_layout()

plt.savefig(os.path.join(folder, "channels_grid.png"))
plt.show()

# =====================================
# TASK 4: CREATE CSV REPORT
# =====================================

report = []

for i, filename in enumerate(filenames):
    original = cv2.imread(os.path.join(folder, filename))

    thumbnail = thumbnails[i]

    gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)

    b, g, r = cv2.split(thumbnail)

    original_height, original_width = original.shape[:2]

    thumb_height, thumb_width = thumbnail.shape[:2]

    color_memory = thumbnail.nbytes
    gray_memory = gray.nbytes

    # Memory assertion
    assert color_memory == 3 * gray_memory

    report.append(
        {
            "filename": filename,
            "original_width": original_width,
            "original_height": original_height,
            "thumbnail_width": thumb_width,
            "thumbnail_height": thumb_height,
            "color_memory_bytes": color_memory,
            "grayscale_memory_bytes": gray_memory,
            "mean_R": np.mean(r),
            "mean_G": np.mean(g),
            "mean_B": np.mean(b),
        }
    )

report_df = pd.DataFrame(report)

report_df.to_csv(os.path.join(folder, "thumb_report.csv"), index=False)

print("\nFinal Report:")
print(report_df.to_string(index=False))

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
