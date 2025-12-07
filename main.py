# main.py
import os
import numpy as np
import streamlit as st
from PIL import Image
import pandas as pd
import altair as alt

# Try to import components for custom HTML navbar (optional)
try:
    import streamlit.components.v1 as components
except Exception:
    components = None

# Import models and preprocessors
from tensorflow.keras.applications.efficientnet import (
    EfficientNetB0, preprocess_input as efficient_preprocess
)
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2, preprocess_input as mobilenet_preprocess
)
from tensorflow.keras.applications.resnet50 import (
    ResNet50, preprocess_input as resnet_preprocess
)
from tensorflow.keras.applications.imagenet_utils import decode_predictions

# Streamlit config
st.set_page_config(page_title="AI Image Classifier", page_icon="🖼", layout="wide")

# -------------------------
# Utility: Load CSS
# -------------------------
def load_css_files(*file_names):
    for file_name in file_names:
        if os.path.exists(file_name):
            try:
                with open(file_name, "r", encoding="utf-8") as f:
                    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
            except Exception:
                pass

# -------------------------
# Preprocess Image
# -------------------------
def preprocess_image(image, preprocess_fn):
    img = image.resize((224, 224))
    img_array = np.array(img)
    if img_array.ndim == 2:
        img_array = np.stack((img_array,) * 3, axis=-1)
    elif img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]
    img_array = preprocess_fn(img_array)
    return np.expand_dims(img_array, axis=0)

# -------------------------
# Load Models
# -------------------------
@st.cache_resource
def load_best_model():
    models = []
    def try_load(name, constructor, preprocess_fn):
        try:
            m = constructor(weights="imagenet", input_shape=(224,224,3))
            models.append((m, preprocess_fn, name))
        except Exception as e:
            print(f"Failed to load {name}: {e}")
    try_load("EfficientNetB0", EfficientNetB0, efficient_preprocess)
    try_load("MobileNetV2", MobileNetV2, mobilenet_preprocess)
    try_load("ResNet50", ResNet50, resnet_preprocess)
    return models

# -------------------------
# Ensemble Classifier
# -------------------------
def classify_ensemble(models_info, image, top_conf_threshold=0.4):
    if not models_info:
        st.error("No models available.")
        return None
    primary_model, primary_preprocess, primary_name = models_info[0]
    try:
        p = preprocess_image(image, primary_preprocess)
        preds = primary_model.predict(p)
    except Exception as e:
        st.error(f"Prediction error with {primary_name}: {e}")
        return None
    top_idx = np.argmax(preds[0])
    top_conf = float(preds[0][top_idx])
    if top_conf >= top_conf_threshold:
        return decode_predictions(preds, top=5)[0]
    ensemble = np.copy(preds)
    count = 1
    for m, prep_fn, name in models_info[1:]:
        try:
            p2 = preprocess_image(image, prep_fn)
            pred2 = m.predict(p2)
            if pred2.shape == ensemble.shape:
                ensemble += pred2
                count += 1
        except Exception:
            pass
    ensemble = ensemble / float(count)
    return decode_predictions(ensemble, top=5)[0]

# -------------------------
# Navbar (Updated)
# -------------------------
def navbar():
    if "page" not in st.session_state:
        st.session_state.page = "home"

    # Create navbar layout with columns
    col1, col2, col3 = st.columns([1, 2, 1])
    
    # Logo section
    with col1:
        st.markdown("<div style='font-size:25px; font-weight:bold; color:white; padding:10px;'>AI Image Classifier</div>", unsafe_allow_html=True)
    
    # Navigation buttons - centered
    with col2:
        nav_col1, nav_col2, nav_col3 = st.columns(3)
        with nav_col1:
            if st.button("🏠 Home", key="nav_home", use_container_width=True):
                st.session_state.page = "home"
                st.rerun()
        with nav_col2:
            if st.button("🔍 Classifier", key="nav_classifier", use_container_width=True):
                st.session_state.page = "classifier"
                st.rerun()
        with nav_col3:
            if st.button("ℹ️ About", key="nav_about", use_container_width=True):
                st.session_state.page = "about"
                st.rerun()
    
    # Icons on the right
    with col3:
        st.markdown("<div style='display:flex; gap:20px; justify-content:flex-end; color:white; font-size:18px; padding:10px;'><span></span><span></span></div>", unsafe_allow_html=True)
    
    # Add dark background styling
    st.markdown("""
    <style>
    [data-testid="stHorizontalBlock"] {
        background: #1a1a1a;
        padding: 10px 25px;
        border-radius: 8px;
        margin-bottom: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
        
/* Navbar button styling */
div.stButton > button {
    background: linear-gradient(90deg, #478ed1, #1e3c72); /* default gradient */
    color: white;
    font-weight: bold;
    border-radius: 12px;
    padding: 15px 10px;
    font-size: 18px;
    width: 100%;
    transition: all 0.3s ease;
}

/* Hover effect */
div.stButton > button:hover {
    background: linear-gradient(90deg, #478ed1,#1e3c72); /* change gradient on hover */
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    color: white;
}

/* Focused/Active button (clicked) */
div.stButton > button:focus {
    background: linear-gradient(90deg, #1e3c72, #478ed1); /* change gradient when active */
    outline: none;
    color: white;
}
</style>


    """, unsafe_allow_html=True)   


# -------------------------
# Home Page
# -------------------------
def home_page():
    bg_url = "https://img.freepik.com/premium-vector/abstract-luxury-background-elegant-technology-wave-lines-vector-design-light-blue-style_548264-135.jpg"
    home_html = f"""
    <style>
    .home-bg {{
        position: relative;
        height: 75vh;
        width: 100%;
        background-image: url("{bg_url}");
        background-size: cover;
        background-position: center;
        border-radius: 14px;
        overflow: hidden;
        margin-bottom: 18px;
    }}
    .overlay {{
        position:absolute; top:0; left:0; right:0; bottom:0;
        background: rgba(0,0,0,0.45);
        display:flex; align-items:center; justify-content:center;
        flex-direction:column;
        color:#fff; padding:30px;
        text-align:center;
    }}
    .typewriter {{
        font-size: 44px; font-weight: 800;
        white-space:nowrap; overflow:hidden;
        border-right:3px solid white;
        width:0;
        animation: typing 3.6s steps(36) forwards, blink 0.8s infinite;
    }}
    @keyframes typing {{ from{{width:0}} to{{width:100%}} }}
    @keyframes blink {{ 50%{{border-color:transparent}} }}
    .subtitle {{
        font-size:18px; opacity:0;
        animation: fadeIn 1.2s ease forwards;
        animation-delay:3.6s;
    }}
    @keyframes fadeIn {{
        from{{opacity:0; transform:translateY(8px)}}
        to{{opacity:1; transform:translateY(0)}}
    }}
    .home-btn {{
        background:#0077FF; color:white; padding:10px 20px;
        border-radius:10px; font-weight:bold; border:none;
        cursor:pointer; font-size:16px;
    }}
    .home-btn:hover {{ background:#1565C0; }}
    </style>

    <div class="home-bg">
        <div class="overlay">
            <div class="typewriter">Welcome to AI Image Classifier</div>
            <div class="subtitle">Upload an image and classify it using AI.</div>
            <br>
            <button class="home-btn" onclick="window.location.reload();">Try Classifier</button>
        </div>
    </div>
    """
    st.markdown(home_html, unsafe_allow_html=True)

# -------------------------
# Classifier Page
# -------------------------
def classifier_page():
    st.header("Image Classifier")
    models = load_best_model()
    if not models:
        st.error("No models available.")
        return

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])
    webcam_image = st.camera_input("Capture Image")  # always available

    image = None
    if uploaded_file:
        image = Image.open(uploaded_file)
    elif webcam_image:
        image = Image.open(webcam_image)

    if image:
        st.image(image, caption="Selected Image", use_container_width=True)

        if st.button("Classify Image"):
            with st.spinner("Analyzing..."):
                preds = classify_ensemble(models, image.convert("RGB"))
                if preds:
                    preds = sorted(preds, key=lambda x:x[2], reverse=True)
                    best_label, best_score = preds[0][1], preds[0][2]
                    st.markdown(f"""
                        <div style="padding:15px; border-radius:10px; background:#f0f8ff; border-left:6px solid #0077ff;">
                            <h3>🔍 Best Prediction</h3>
                            <h2>{best_label} — {best_score:.2%}</h2>
                        </div>
                    """, unsafe_allow_html=True)

                    st.subheader("All Predictions:")
                    for _, label, score in preds:
                        color = "#4CAF50" if score>0.7 else "#FFC107" if score>0.3 else "#F44336"
                        st.markdown(f"""
                            <div style="background:#ddd; border-radius:10px; padding:3px; width:100%">
                                <div style="width:{score*100}%; background:{color}; padding:5px; border-radius:10px;">
                                    {label} — {score:.2%}
                                </div>
                            </div>
                            <br>
                        """, unsafe_allow_html=True)

                    pred_data = pd.DataFrame({
                        "Label":[label for _, label, _ in preds],
                        "Confidence":[score for _, _, score in preds]
                    })
                    chart = alt.Chart(pred_data).mark_bar().encode(
                        x=alt.X("Label", sort="-y"),
                        y="Confidence",
                        color=alt.Color("Confidence", scale=alt.Scale(scheme='viridis'))
                    ).properties(width=600, height=300)
                    st.altair_chart(chart)
                else:
                    st.warning("No predictions found.")
    else:
        st.info("Upload or capture an image.")

# -------------------------
# About Page
# -------------------------
def about_page():
    st.title("About")
    st.write("""
    This Image Classifier application is built using state-of-the-art deep learning models that are 
    pre-trained on the ImageNet dataset. It supports multiple models to ensure high accuracy and 
    reliable predictions:

    • EfficientNetB0 – Optimized for high accuracy with efficient architecture  
    • MobileNetV2 – Lightweight and fast, suitable for mobile and edge devices  
    • ResNet50 – Powerful deep residual network known for strong feature extraction  

    The system selects the best prediction from all models or performs model averaging to improve 
    overall performance. This tool demonstrates practical image classification using modern 
    computer vision techniques.
    """)


# -------------------------
# MAIN APP
# -------------------------
def main():
    load_css_files("navbar.css","main.css","home.css")
    navbar()
    page = st.session_state.get("page","home")
    if page=="home":
        home_page()
    elif page=="classifier":
        classifier_page()
    elif page=="about":
        about_page()
    else:
        home_page()

if __name__=="__main__":
    main()
