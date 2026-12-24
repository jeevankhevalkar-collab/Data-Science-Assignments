from PIL import Image  # noqa: I001
from inference import load_model, predict_image
import os

model = load_model()

os.makedirs("samples", exist_ok=True)

for file in os.listdir("samples"):
    if file.lower().endswith((".png", ".jpg", ".jpeg")):
        image = Image.open(os.path.join("samples", file))

        predicted_class, probabilities = predict_image(image)

        print("\nImage:", file)
        print("Predicted Class:", predicted_class)
        print("Probabilities:", probabilities)
