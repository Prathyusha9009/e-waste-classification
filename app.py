"""Gradio demo. Run train.py first, then: python app.py"""
import json
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("ewaste_model.keras")
classes = json.loads(Path("class_names.json").read_text())


def predict(img):
    if img is None:
        return None
    x = tf.image.resize(np.array(img.convert("RGB")), (128, 128))  # same as training
    probs = model.predict(x[None], verbose=0)[0]
    return {c: float(p) for c, p in zip(classes, probs)}


gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="E-waste photo"),
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    title="E-Waste Image Classifier",
    description="Recognises: " + ", ".join(classes) + ". Other objects are forced into one of these.",
).launch()
