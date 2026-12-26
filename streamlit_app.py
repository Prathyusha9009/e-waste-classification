
import json
import requests
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

REPO = "Prathyusha9009/e-waste-classification"
MODEL_PATH = Path("ewaste_model.keras")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        api_url = f"https://api.github.com/repos/{REPO}/releases/latest"
        response = requests.get(api_url, timeout=30)
        response.raise_for_status()

        assets = response.json()["assets"]
        model_asset = next(
            (a for a in assets if a["name"] == "ewaste_model.keras"),
            None
        )

        if model_asset is None:
            raise RuntimeError("Model file not found in GitHub Release.")

        download = requests.get(
            model_asset["browser_download_url"], timeout=300
        )
        download.raise_for_status()
        MODEL_PATH.write_bytes(download.content)

    return tf.keras.models.load_model(str(MODEL_PATH))

@st.cache_data
def load_classes():
    return json.loads(Path("class_names.json").read_text())

st.set_page_config(page_title="E-Waste Classifier", page_icon="♻️")

st.title("♻️ E-Waste Image Classifier")
st.write("Upload an electronic waste image to predict its category.")

classes = load_classes()
model = load_model()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = tf.keras.utils.load_img(
        uploaded_file, target_size=(128, 128)
    )

    st.image(image, caption="Uploaded Image", width=300)

    if st.button("Classify Image"):
        x = tf.keras.utils.img_to_array(image)
        probs = model.predict(x[None], verbose=0)[0]

        results = {
            c: float(p) for c, p in zip(classes, probs)
        }

        best = max(results, key=results.get)

        st.success(f"Prediction: {best}")
        st.metric("Confidence", f"{results[best] * 100:.2f}%")
        st.subheader("Top 3 Predictions")
        st.bar_chart(
            dict(sorted(results.items(),
                        key=lambda item: item[1],
                        reverse=True)[:3])
        )

st.caption("Powered by EfficientNetV2B0")
