import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import webbrowser
from PIL import Image
from collections import Counter

# Load YOLO model
model = YOLO("yolov8n.pt")

st.set_page_config(page_title="Smart Detection Interface", page_icon="🎯", layout="centered")
st.title("🎯 Smart Detection Interface")
st.markdown("### Choose a Module:")

# --- Radio Buttons for Modules ---
option = st.radio(
    "Select a module:",
    ["📷 Real-Time Object Detection", "🌐 Smart Web Search", "📊 Object Count & Summary"]
)

# -------------------------------------------------------
# MODULE 1: Real-time Object Detection
# -------------------------------------------------------
if option == "📷 Real-Time Object Detection":
    st.markdown("### Real-time Object Detection using Webcam")
    run = st.checkbox("Start Detection")

    if run:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            annotated_frame = results[0].plot()
            stframe.image(annotated_frame, channels="BGR")

        cap.release()

# -------------------------------------------------------
# MODULE 2: Smart Web Search based on Detected Object
# -------------------------------------------------------
elif option == "🌐 Smart Web Search":
    st.markdown("### Detect Object and Open Related Website")
    st.info("📱 Show a **phone** → opens Tecno Mobile site\n🪥 Show a **toothbrush** → opens Oral-B site")

    run = st.checkbox("Start Smart Detection")

    if run:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            annotated_frame = results[0].plot()
            stframe.image(annotated_frame, channels="BGR")

            names = results[0].names
            detected = [names[int(cls)] for cls in results[0].boxes.cls]

            if "cell phone" in detected:
                st.success("📱 Phone detected! Opening Tecno Mobile site...")
                webbrowser.open("https://www.tecno-mobile.com/")
                break
            elif "toothbrush" in detected:
                st.success("🪥 Toothbrush detected! Opening Oral-B site...")
                webbrowser.open("https://www.oralb.com/")
                break

        cap.release()

# -------------------------------------------------------
# MODULE 3: Object Count & Summary
# -------------------------------------------------------
elif option == "📊 Object Count & Summary":
    st.markdown("### Upload an Image to Count Detected Objects")
    uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        img_np = np.array(image)
        results = model(img_np)
        annotated_img = results[0].plot()
        st.image(annotated_img, caption="Detected Objects", use_container_width=True)

        # Count detected objects
        names = results[0].names
        detected = [names[int(cls)] for cls in results[0].boxes.cls]
        counts = Counter(detected)

        if counts:
            st.markdown("### 📋 Object Summary")
            st.table({"Object": list(counts.keys()), "Count": list(counts.values())})
        else:
            st.warning("No objects detected in the uploaded image.")
