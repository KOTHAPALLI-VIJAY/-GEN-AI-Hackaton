import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import io

# ---------------- SETTINGS ----------------
IMG_SIZE = 256   # MUST match trained model
OUTPUT_SIZE = 512

st.set_page_config(
    page_title="AI Image Colorization",
    page_icon="🎨",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
# ---------------- ULTRA ATTRACTIVE TITLE ----------------
st.markdown("""
<style>
.big-title {
    font-size: 65px;
    font-weight: 900;
    text-align: center;
    margin-top: 20px;
    margin-bottom: 10px;
    background: linear-gradient(90deg, #00F5A0, #00D9F5, #7F00FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0px 0px 25px rgba(0, 217, 245, 0.5);
}

.tagline {
    text-align: center;
    font-size: 20px;
    color: #A0AEC0;
    margin-bottom: 40px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">🎨 AI Image Colorization</div>',
            unsafe_allow_html=True)

st.markdown('<div class="tagline">Transform Black & White Images into Stunning Colors using Pix2Pix GAN</div>',
            unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<p class="title">🎨 AI Image Colorization</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Transform Black & White Images into Color using Pix2Pix GAN</p>', unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "checkpoints/generator_colorization.keras",
        compile=False
    )

model = load_model()

# ---------------- UPLOAD ----------------
st.markdown("### 📤 Upload Image")
uploaded_file = st.file_uploader("Upload any image file")

if uploaded_file:

    try:
        with st.spinner("Colorizing image... 🎨 Please wait"):

            # Read image using PIL (supports all formats)
            pil_image = Image.open(uploaded_file).convert("RGB")
            original = np.array(pil_image)

            # Show image details
            st.info(f"📁 File Name: {uploaded_file.name}")
            st.info(f"📐 Resolution: {original.shape[1]} x {original.shape[0]}")

            # Resize for model input
            img = cv2.resize(original, (IMG_SIZE, IMG_SIZE))
            img = img / 127.5 - 1

            # Convert to grayscale
            gray = cv2.cvtColor(
                (img * 127.5 + 127.5).astype(np.uint8),
                cv2.COLOR_RGB2GRAY
            )

            gray = gray / 127.5 - 1
            gray = np.expand_dims(gray, axis=-1)
            gray = np.expand_dims(gray, axis=0)

            # Predict
            prediction = model.predict(gray)[0]
            prediction = (prediction + 1) / 2
            prediction = (prediction * 255).astype(np.uint8)

            # Upscale for better display
            prediction = cv2.resize(
                prediction,
                (OUTPUT_SIZE, OUTPUT_SIZE),
                interpolation=cv2.INTER_CUBIC
            )

        # ---------------- DISPLAY ----------------
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 🖤 Original Image")
            st.image(original, use_container_width=True)

        with col2:
            st.markdown("#### 🌈 Colorized Image")
            st.image(prediction, use_container_width=True)

        # ---------------- DOWNLOAD BUTTON ----------------
        result_image = Image.fromarray(prediction)
        buf = io.BytesIO()
        result_image.save(buf, format="PNG")
        byte_im = buf.getvalue()

        st.download_button(
            label="⬇ Download Colorized Image",
            data=byte_im,
            file_name="colorized_image.png",
            mime="image/png"
        )

        st.success("✅ Colorization Complete!")

    except Exception:
        st.error("❌ Please upload a valid image file.")

# ---------------- FOOTER ----------------
st.markdown("""
---
<p class="footer">
Built with ❤️ using Pix2Pix GAN | Generative AI Project
</p>
""", unsafe_allow_html=True)