
import streamlit as st  # type: ignore # noqa: I001
from PIL import Image
import pandas as pd

from inference import load_model, predict_image

st.set_page_config(
    page_title="Vehicle Classifier",
    page_icon="🚗",
    layout="centered"
)

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

st.title("🚗 Vehicle Classification App")
st.write("Upload a vehicle image to predict its class.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    predicted_class, probabilities = predict_image(image)

    confidence = probabilities[predicted_class] * 100

    st.subheader("Prediction")

    st.success(f"Predicted Class: {predicted_class}")

    st.write(f"Confidence: {confidence:.2f}%")

    st.subheader("Class Probabilities")

    df = pd.DataFrame(
        list(probabilities.items()),
        columns=["Class", "Probability"]
    )

    df = df.set_index("Class")

    st.bar_chart(df)
