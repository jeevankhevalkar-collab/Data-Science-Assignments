import streamlit as st
import pandas as pd
import json
from pathlib import Path
import plotly.express as px
import tensorflow as tf

st.title("Model Info")
model_path = Path("demand_model.keras")
history_path = Path("demand_history.json")

if not model_path.exists():
    st.warning("demand_model.keras not found. Run train_demand_model.py first.")
    st.stop()

try:
    model = tf.keras.models.load_model(model_path)
    rows = []
    for layer in model.layers:
        rows.append({
            "Layer Name": layer.name,
            "Output Shape": str(getattr(layer, "output_shape", "See model summary")),
            "Parameters": layer.count_params()
        })
    st.subheader("Model Architecture")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.metric("Total Parameters", f"{model.count_params():,}")

    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if "accuracy" in history and "val_accuracy" in history:
            acc = pd.DataFrame({
                "Epoch": range(1, len(history["accuracy"]) + 1),
                "Training Accuracy": history["accuracy"],
                "Validation Accuracy": history["val_accuracy"]
            }).melt("Epoch", var_name="Metric", value_name="Value")
            st.plotly_chart(px.line(acc, x="Epoch", y="Value", color="Metric",
                                    title="Training and Validation Accuracy"), use_container_width=True)
        if "loss" in history and "val_loss" in history:
            loss = pd.DataFrame({
                "Epoch": range(1, len(history["loss"]) + 1),
                "Training Loss": history["loss"],
                "Validation Loss": history["val_loss"]
            }).melt("Epoch", var_name="Metric", value_name="Value")
            st.plotly_chart(px.line(loss, x="Epoch", y="Value", color="Metric",
                                    title="Training and Validation Loss"), use_container_width=True)
    else:
        st.warning("Training history not found. Run train_demand_model.py.")
except (OSError, ValueError, ImportError) as exc:
    st.error(f"Could not load model information: {exc}")
