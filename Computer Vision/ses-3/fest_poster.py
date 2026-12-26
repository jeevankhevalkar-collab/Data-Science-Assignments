import cv2  # noqa: I001
import numpy as np  # noqa: F401
import matplotlib.pyplot as plt
import os

# =====================================
# TASK 4: LOAD AND RESIZE PHOTO
# =====================================

folder = os.path.dirname(os.path.abspath(__file__))

img = cv2.imread(os.path.join(folder, "fest_photo.jpg"))

if img is None:
    raise FileNotFoundError("fest_photo.jpg not found!")

print("Original Image Shape:", img.shape)

# Resize image to 1200 x 900
banner = cv2.resize(img, (1200, 900), interpolation=cv2.INTER_AREA)

cv2.imwrite(os.path.join(folder, "banner_base.jpg"), banner)

print("Banner Shape:", banner.shape)

# =====================================
# TASK 1: CROP 600 x 600 SQUARE
# =====================================

height, width = banner.shape[:2]

# Center coordinates
x1 = (width - 600) // 2
y1 = (height - 600) // 2

x2 = x1 + 600
y2 = y1 + 600

# NumPy slicing
cropped = banner[y1:y2, x1:x2]

# Check shape
assert cropped.shape == (600, 600, 3)

cv2.imwrite(os.path.join(folder, "insta_post.jpg"), cropped)

print("Instagram Post Shape:", cropped.shape)

# =====================================
# TASK 2: ROTATION AND FLIPPING
# =====================================

h, w = banner.shape[:2]

center = (w // 2, h // 2)

# Rotate 15 degrees
matrix1 = cv2.getRotationMatrix2D(center, 15, 1.0)
rotate_15 = cv2.warpAffine(banner, matrix1, (w, h))

# Rotate -15 degrees
matrix2 = cv2.getRotationMatrix2D(center, -15, 1.0)
rotate_minus15 = cv2.warpAffine(banner, matrix2, (w, h))

# Rotate 90 degrees
matrix3 = cv2.getRotationMatrix2D(center, 90, 1.0)
rotate_90 = cv2.warpAffine(banner, matrix3, (w, h))

# Flip horizontally
flip_horizontal = cv2.flip(banner, 1)

# Flip vertically
flip_vertical = cv2.flip(banner, 0)

# Display gallery
images = [rotate_15, rotate_minus15, rotate_90, flip_horizontal, flip_vertical]

titles = ["Rotate 15", "Rotate -15", "Rotate 90", "Horizontal Flip", "Vertical Flip"]

plt.figure(figsize=(16, 6))

for i in range(5):
    plt.subplot(1, 5, i + 1)

    rgb = cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB)

    plt.imshow(rgb)
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()

plt.savefig(os.path.join(folder, "variation_gallery.png"))

plt.show()

# =====================================
# TASK 3: MAKE STORY FUNCTION
# =====================================


def make_story(img):

    height, width = img.shape[:2]

    # Center crop 450 x 800
    x1 = (width - 450) // 2
    y1 = (height - 800) // 2

    x2 = x1 + 450
    y2 = y1 + 800

    cropped = img[y1:y2, x1:x2]

    assert cropped.shape == (800, 450, 3)

    # Rotate by 5 degrees
    h, w = cropped.shape[:2]

    center = (w // 2, h // 2)

    matrix = cv2.getRotationMatrix2D(center, 5, 1.0)

    rotated = cv2.warpAffine(cropped, matrix, (w, h))

    # Horizontal flip
    flipped = cv2.flip(rotated, 1)

    # Resize to 1080 x 1920
    story = cv2.resize(flipped, (1080, 1920), interpolation=cv2.INTER_AREA)

    return story


# Call function
story_image = make_story(banner)

# Check final shape
assert story_image.shape == (1920, 1080, 3)

cv2.imwrite(os.path.join(folder, "fest_story.jpg"), story_image)

print("Story Shape:", story_image.shape)

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
