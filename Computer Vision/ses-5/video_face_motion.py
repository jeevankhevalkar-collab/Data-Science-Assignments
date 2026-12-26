
import cv2  # noqa: I001
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import os

# Folder path
folder = os.path.dirname(os.path.abspath(__file__))

# Haar Cascade
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Haar cascade load nahi hua!")

# ==================================================
# TASK 2: WEBCAM CAPTURE - 10 FRAMES
# ==================================================

print("\nTASK 2: Starting Webcam Capture")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Webcam open nahi hua. Camera permission check karo.")

# Camera adjustment: discard first 5 frames
for i in range(5):
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Camera se frame nahi mila.")
    time.sleep(0.5)

webcam_images = []

for i in range(10):
    ret, frame = cap.read()

    if not ret:
        cap.release()
        raise RuntimeError(f"Frame {i} capture nahi hua.")

    filename = os.path.join(folder, f"cam_{i:02d}.jpg")
    cv2.imwrite(filename, frame)

    webcam_images.append(frame)
    print(f"Saved: cam_{i:02d}.jpg")

    time.sleep(0.5)

cap.release()

# Webcam grid
fig, axes = plt.subplots(2, 5, figsize=(15, 7))

for i, ax in enumerate(axes.flat):
    rgb = cv2.cvtColor(webcam_images[i], cv2.COLOR_BGR2RGB)
    ax.imshow(rgb)
    ax.set_title(f"Camera {i:02d}")
    ax.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(folder, "webcam_grid.png"))
plt.close()

print("webcam_grid.png saved")


# ==================================================
# TASK 3: FACE DETECTION IN 10 WEBCAM IMAGES
# ==================================================

print("\nTASK 3: Face Detection")

fig, axes = plt.subplots(2, 5, figsize=(15, 7))

for i, ax in enumerate(axes.flat):

    filename = os.path.join(folder, f"cam_{i:02d}.jpg")
    img = cv2.imread(filename)

    if img is None:
        raise FileNotFoundError(filename)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    marked = img.copy()

    for (x, y, w, h) in faces:
        cv2.rectangle(
            marked,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    print(f"cam_{i:02d}.jpg: {len(faces)} face(s) found")

    rgb = cv2.cvtColor(marked, cv2.COLOR_BGR2RGB)
    ax.imshow(rgb)
    ax.set_title(f"Frame {i:02d}: {len(faces)} face(s)")
    ax.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(folder, "faces_marked_grid.png"))
plt.close()

print("faces_marked_grid.png saved")


# ==================================================
# TASK 4: MOTION DETECTION AND CSV
# ==================================================

print("\nTASK 4: Motion Detection")

video_path = os.path.join(folder, "door_clip.mp4")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError("door_clip.mp4 nahi mila!")

original_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

motion_data = []
previous_gray = None
frame_no = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize width to 480
    height, width = frame.shape[:2]
    new_height = int(height * 480 / width)

    resized = cv2.resize(frame, (480, new_height))

    # Blur and grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if previous_gray is None:
        motion_pixels = 0
        motion_flag = False

    else:
        difference = cv2.absdiff(previous_gray, blurred)

        _, threshold = cv2.threshold(
            difference,
            25,
            255,
            cv2.THRESH_BINARY
        )

        motion_pixels = int(np.count_nonzero(threshold))

        total_pixels = threshold.shape[0] * threshold.shape[1]
        motion_percentage = (motion_pixels / total_pixels) * 100

        motion_flag = motion_percentage > 2

    motion_data.append({
        "frame_no": frame_no,
        "motion_pixels": motion_pixels,
        "motion_flag": motion_flag
    })

    previous_gray = blurred
    frame_no += 1

cap.release()

# Save motion CSV
motion_df = pd.DataFrame(motion_data)

motion_csv_path = os.path.join(folder, "motion_log.csv")
motion_df.to_csv(motion_csv_path, index=False)

print("motion_log.csv saved")
print("Input frames:", original_frame_count)
print("Processed frames:", frame_no)


# ==================================================
# TASK 1: ANNOTATED VIDEO
# ==================================================

print("\nTASK 1: Creating Annotated Video")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Video dobara open nahi hua!")

output_path = os.path.join(folder, "door_clip_annotated.mp4")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

# Read first frame to determine output dimensions
ret, first_frame = cap.read()

if not ret:
    cap.release()
    raise RuntimeError("Video ka first frame read nahi hua.")

h, w = first_frame.shape[:2]
output_height = int(h * 480 / w)

writer = cv2.VideoWriter(
    output_path,
    fourcc,
    cap.get(cv2.CAP_PROP_FPS) or 25,
    (480, output_height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("VideoWriter open nahi hua!")

# Go back to first frame
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

output_frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]
    new_height = int(height * 480 / width)

    resized = cv2.resize(frame, (480, new_height))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Haar face detection
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, fw, fh) in faces:
        cv2.rectangle(
            resized,
            (x, y),
            (x + fw, y + fh),
            (0, 255, 0),
            2
        )

    # Frame number
    cv2.putText(
        resized,
        f"Frame: {output_frame_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Add MOTION text if CSV flags it
    if output_frame_count < len(motion_data):
        if motion_data[output_frame_count]["motion_flag"]:
            cv2.putText(
                resized,
                "MOTION",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

    writer.write(resized)
    output_frame_count += 1

cap.release()
writer.release()

# Verify output frame count
check = cv2.VideoCapture(output_path)
written_frame_count = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
check.release()

assert output_frame_count == frame_no, "Input/output processed frame count mismatch!"
assert written_frame_count == output_frame_count, "Saved video frame count mismatch!"

print("Input processed frames:", frame_no)
print("Output written frames:", written_frame_count)

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
