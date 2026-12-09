from pathlib import Path
import io
import warnings

import pandas as pd
from PIL import Image
import streamlit as st
import torch

from inference import gradcam, load_bundle, rgb


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SkinSight AI | Skin Analysis",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #F7F8F4;
    color: #23382F;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Typography */
h1, h2, h3 {
    color: #193B2D !important;
    font-family: 'Arial', sans-serif;
}

p, label {
    color: #53645A;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #183D2D, #315C45);
    padding: 42px;
    border-radius: 22px;
    color: white;
    margin-bottom: 30px;
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    font-weight: 750;
    margin-bottom: 10px;
}

.hero p {
    color: #DCE9DF;
    font-size: 16px;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.13);
    padding: 7px 13px;
    border-radius: 20px;
    color: #E5F2E7;
    font-size: 12px;
    margin-bottom: 15px;
}

/* Section headings */
.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #193B2D;
    margin-top: 25px;
    margin-bottom: 5px;
}

.section-subtitle {
    font-size: 14px;
    color: #829087;
    margin-bottom: 22px;
}

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E5EBE4;
    border-radius: 17px;
}

/* Upload area */
div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #A7BDAA;
    border-radius: 16px;
    padding: 15px;
}

/* Buttons */
.stButton button {
    background: #315C45;
    color: white;
    border-radius: 10px;
    border: none;
}

.stButton button:hover {
    background: #193B2D;
    color: white;
}

/* Metric styling */
div[data-testid="stMetric"] {
    background: #F0F5EF;
    border: 1px solid #E0EADF;
    padding: 17px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #64776A;
}

div[data-testid="stMetricValue"] {
    color: #193B2D;
}

/* Progress bars */
.stProgress > div > div > div {
    background-color: #527D60;
}

/* Divider */
hr {
    border-color: #E3E9E1;
}

/* Footer */
.footer {
    text-align: center;
    color: #89968B;
    font-size: 12px;
    padding-top: 30px;
}

/* Hide default decoration */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HERO
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">ARTIFICIAL INTELLIGENCE · DEEP LEARNING</div>
    <h1>SkinSight AI</h1>
    <p>
        Explore facial skin image classification powered by
        EfficientNet-B0 deep learning technology.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# INFORMATION
# --------------------------------------------------

st.markdown("""
<div style="
background:#EEF3EB;
border-left:4px solid #527D60;
padding:15px 19px;
border-radius:9px;
margin-bottom:28px;
">
<b style="color:#315C45;">Educational demonstration</b>
<p style="margin:5px 0 0 0;font-size:13px;">
This AI application is not a medical diagnostic tool.
Predictions should not replace professional medical assessment.
The model assigns every image to one of its trained classes,
so unrelated images may also receive high confidence scores.
</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def resources():
    return load_bundle(Path(__file__).resolve().parent)


try:
    model, labels, transform = resources()

except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown('<div class="section-title">01 — Upload an image</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-subtitle">Choose a clear facial skin photograph to begin analysis.</div>',
    unsafe_allow_html=True
)

upload = st.file_uploader(
    "Upload facial photograph",
    type=["jpg", "jpeg", "png"],
    help="JPEG or PNG, maximum 10 MB."
)


if upload:

    # Validate image
    try:
        if upload.size > 10 * 1024**2:
            raise ValueError("File exceeds 10 MB.")

        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(io.BytesIO(upload.getvalue())) as im:

                if im.format not in {"PNG", "JPEG"}:
                    raise ValueError("Only JPEG and PNG images are accepted.")

                if im.width * im.height > 24_000_000:
                    raise ValueError("Image exceeds 24 megapixels.")

                im.verify()

            with Image.open(io.BytesIO(upload.getvalue())) as im:
                photo = rgb(im)

    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ) as error:

        st.error(f"Unable to read image: {error}")
        st.stop()


    # --------------------------------------------------
    # IMAGE AND PREDICTION
    # --------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-title">02 — Analysis results</div>',
        unsafe_allow_html=True
    )

    batch = transform(photo).unsqueeze(0)

    with torch.no_grad():
        scores = model(batch).softmax(1)[0].tolist()

    ranked = pd.Series(
        scores,
        index=labels,
        name="Model probability"
    ).sort_values(ascending=False)


    # Main results layout
    left, right = st.columns([1, 1.25], gap="large")

    with left:

        with st.container(border=True):

            st.markdown("**Uploaded photograph**")

            st.image(
                photo,
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: {photo.width} × {photo.height}"
            )


    with right:

        with st.container(border=True):

            st.markdown("**AI prediction**")

            predicted_class = ranked.index[0]
            confidence = float(ranked.iloc[0])

            st.markdown(
                f"""
                <div style="
                    background:#EEF4EC;
                    padding:22px;
                    border-radius:14px;
                    margin:10px 0;
                ">
                    <div style="
                        color:#718376;
                        font-size:12px;
                        text-transform:uppercase;
                        letter-spacing:1px;
                    ">Predicted class</div>

                    <div style="
                        color:#193B2D;
                        font-size:30px;
                        font-weight:750;
                        margin-top:8px;
                    ">{predicted_class}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Model confidence",
                f"{confidence:.1%}"
            )

            st.caption(
                "Confidence represents the model's softmax output, "
                "not a measure of diagnostic certainty."
            )


    # --------------------------------------------------
    # TOP 3 PREDICTIONS
    # --------------------------------------------------

    st.markdown(
        '<div class="section-title">03 — Prediction breakdown</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Comparison of the model probabilities.</div>',
        unsafe_allow_html=True
    )

    top_predictions = ranked.head(3)

    for index, (name, value) in enumerate(top_predictions.items()):

        col1, col2 = st.columns([3, 1])

        with col1:
            st.markdown(f"**{index + 1}. {name}**")

        with col2:
            st.markdown(
                f"<div style='text-align:right;color:#315C45;"
                f"font-weight:700;'>{value:.1%}</div>",
                unsafe_allow_html=True
            )

        st.progress(float(value))


    # --------------------------------------------------
    # GRAD-CAM
    # --------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-title">04 — Model visualization</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Explore the regions influencing the model prediction.'
        '</div>',
        unsafe_allow_html=True
    )

    if st.checkbox("Generate Grad-CAM visualization"):

        try:

            with st.spinner("Generating visualization..."):

                heatmap = gradcam(
                    model,
                    batch,
                    labels.index(predicted_class)
                )

            st.image(
                heatmap,
                caption=(
                    "Grad-CAM visualization. Highlights model-relevant "
                    "regions; it does not localize a medical condition."
                ),
                use_container_width=True
            )

        except (RuntimeError, ValueError, AttributeError) as error:

            st.warning(f"Grad-CAM unavailable: {error}")


else:

    st.markdown("""
    <div style="
        background:white;
        border:1px solid #E5EBE4;
        border-radius:17px;
        padding:35px;
        text-align:center;
        margin-top:15px;
    ">
        <div style="
            font-size:18px;
            color:#315C45;
            font-weight:700;
        ">Ready for analysis</div>

        <p style="color:#87958A;font-size:14px;">
            Upload a facial skin photograph above to explore
            the model's predictions and visualizations.
        </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <hr>
    <b>SkinSight AI</b><br>
    EfficientNet-B0 · PyTorch · Streamlit<br>
    Educational Deep Learning Project
</div>
""", unsafe_allow_html=True)
