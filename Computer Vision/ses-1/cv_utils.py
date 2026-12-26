import cv2


def load_rgb(path):

    img = cv2.imread(path)

    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return rgb_img
