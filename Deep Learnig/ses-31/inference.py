import os  # noqa: I001
import numpy as np
import tensorflow as tf
from PIL import Image  # noqa: F401

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "vehicle_tl_model.keras")

CLASS_NAMES = ["automobile", "ship", "truck", "airplane"]

IMG_SIZE = (64, 64)


def load_model():

    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)

    baseline_path = os.path.join(BASE_DIR, "baseline_vehicle.keras")

    return tf.keras.models.load_model(baseline_path)


def predict_image(pil_image, model=None):

    if model is None:
        model = load_model()

    image = pil_image.convert("RGB")

    image = image.resize(IMG_SIZE)

    image_array = np.array(image).astype("float32") / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    probabilities = {
        CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))
    }

    predicted_class = CLASS_NAMES[np.argmax(predictions)]

    return predicted_class, probabilities
