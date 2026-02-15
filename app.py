import os
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

# Page config
st.set_page_config(page_title="handwritten_digit_recognition", layout="centered")

st.title("handwritten_digit_recognition")
st.write("Upload a handwritten digit image (preferably black digit on white background).")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "mnist_cnn_model.h5")

# Load model
model = load_model(MODEL_PATH)

st.subheader("Upload Image")
uploaded = st.file_uploader("Choose an image (PNG/JPG)", type=["png", "jpg", "jpeg"])

def preprocess_image(img: Image.Image) -> np.ndarray:
    # Convert to grayscale
    img = img.convert("L")

    # Invert colors if background is dark (simple heuristic)
    # MNIST is white background with dark digit
    img_array = np.array(img)
    if img_array.mean() < 127:
        img = ImageOps.invert(img)

    # Resize to 28x28
    img = img.resize((28, 28))

    # Normalize to [0,1]
    arr = np.array(img).astype("float32") / 255.0

    # MNIST expects shape (1, 28, 28, 1)
    arr = arr.reshape(1, 28, 28, 1)
    return arr

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    X = preprocess_image(image)
    preds = model.predict(X)[0]
    pred_class = int(np.argmax(preds))
    confidence = float(np.max(preds))

    st.success(f"Prediction: **{pred_class}**  |  Confidence: **{confidence:.3f}**")

    st.subheader("Probabilities")
    prob_table = {str(i): float(preds[i]) for i in range(10)}
    st.json(prob_table)

st.caption("Model: CNN trained on MNIST (28x28 grayscale digits).")
