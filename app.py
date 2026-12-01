
import streamlit as st
from pathlib import Path
import sys
import os

st.set_page_config(
    page_title="Smart Garbage Classification",
    page_icon="♻️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

st.title("♻️ Smart Garbage Classification System")
st.write("AI-powered waste classification and segregation.")

st.sidebar.header("Navigation")
mode = st.sidebar.radio(
    "Select Mode",
    ["Home", "Project Information"]
)

if mode == "Home":
    st.header("Welcome!")
    st.write(
        "This application is designed to classify waste, "
        "detect garbage objects and recommend proper disposal methods."
    )

    st.info("Upload an image to get started.")

    uploaded_file = st.file_uploader(
        "Upload a garbage image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        st.warning(
            "Prediction will be enabled after connecting your trained model."
        )

elif mode == "Project Information":
    st.header("About the Project")
    st.write("""
    **Project:** Intelligent Waste Classification,
    Segmentation & Segregation System

    **Technologies:**
    - Python
    - Streamlit
    - OpenCV
    - TensorFlow / MobileNetV2
    - YOLO Object Detection
    - Deep Learning

    **Features:**
    - Waste classification
    - Object detection and segmentation
    - Image quality analysis
    - Waste segregation recommendations
    - CSV and PDF reports
    """)
