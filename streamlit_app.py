import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# Load model
model = load_model("models/medical_model.h5")
classes = ["Normal", "Pneumonia"]

# Page config
st.set_page_config(page_title="Medical AI Dashboard", layout="wide")

# Sidebar navigation
st.sidebar.title("🧠 Medical AI")
page = st.sidebar.radio("Go to", ["🏠 Dashboard", "📤 Upload & Predict", "📊 Model Performance"])

# ---------------- DASHBOARD ----------------
if page == "🏠 Dashboard":
    st.title("🧠 AI-Based Medical Image Analysis")

    st.markdown("### 🚀 Project Overview")
    st.write("This system analyzes medical images and predicts diseases using AI.")

# ---------------- UPLOAD ----------------
elif page == "📤 Upload & Predict":
    st.title("📤 Upload Medical Image")

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        # Preprocess
        img = np.array(image)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        # Prediction
        prediction = model.predict(img)
        result = classes[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        with col2:
            st.subheader("Prediction Result")
            st.success(f"{result}")
            st.info(f"Confidence: {confidence:.2f}%")

# ---------------- PERFORMANCE ----------------
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Accuracy Graph")
        st.image("outputs/accuracy_graph.png")

    with col2:
        st.subheader("Confusion Matrix")
        st.image("outputs/confusion_matrix.png")