
# 1. Import Libraries
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = 64   # must be the same size used in train.py


# 2. Load the trained model (cached so it is loaded only once)
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("artifacts/fruit_model.keras")
    with open("artifacts/class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


model, class_names = load_model()


# 3. App Information
st.title("Fruit Classification and Ripeness Detection")
st.header("CSDS4208 Deep Learning Project")
app_desc = """
This app uses a CNN model trained on fruit images to predict the
fruit type and its ripeness level. Upload an image to see the result.
"""
st.write(app_desc)


# 4. Function for Uploading Image
def upload_file():
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded_file is not None:
        uploaded_image = Image.open(uploaded_file).convert("RGB")
        st.image(uploaded_image, caption="Uploaded Image", width=400)
        return uploaded_file, uploaded_image
    else:
        return None, None


# 5. Function for Classifying Image
def classify_image(uploaded_image, model, class_names):
    # Resize and convert the image into a NumPy array
    x = uploaded_image.resize((IMG_SIZE, IMG_SIZE))
    x = np.array(x, dtype=np.float32) / 255.0

    # Add batch dimension
    x = np.expand_dims(x, axis=0)

    # Make prediction (the model outputs logits, so apply softmax)
    logits = model.predict(x)
    probs = tf.nn.softmax(logits[0]).numpy()

    best = int(np.argmax(probs))
    label = class_names[best]
    if "_" in label:
        fruit, ripeness = label.split("_", 1)
    else:
        fruit, ripeness = label, "-"

    st.subheader("Classification Results")
    col1, col2 = st.columns(2)
    col1.metric("Fruit Type", fruit.capitalize())
    col2.metric("Ripeness", ripeness.capitalize())
    st.write(f"Confidence: {probs[best] * 100:.2f}%")

    # Display top 3 predictions
    st.write("Top 3 predictions:")
    top3 = np.argsort(probs)[::-1][:3]
    for i, idx in enumerate(top3):
        st.write(f"{i + 1}. {class_names[idx]}: {probs[idx] * 100:.2f}%")


# 6. Image Upload
st.subheader("Image Upload")
uploaded_file, uploaded_image = upload_file()


# 7. Display Image Information and Classify
if uploaded_file is not None:
    st.write(f"Image size: {uploaded_image.size} pixels")
    st.write(f"File name: {uploaded_file.name}")
    classify_image(uploaded_image, model, class_names)
else:
    st.info("No image uploaded yet. Upload an image.")
