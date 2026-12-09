from pathlib import Path
import io
import warnings

import pandas as pd
from PIL import Image
import streamlit as st
import torch

from inference import gradcam, load_bundle, rgb


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SkinSight AI | Facial Skin Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #F7F8F4;
    color: #263B30;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #193B2D !important;
}

p {
    color: #657369;
}

.hero {
    background: linear-gradient(120deg, #183D2D, #42694F);
    padding: 42px;
    border-radius: 22px;
    margin-bottom: 28px;
}

.hero h1 {
    color: white !important;
    font-size: 40px;
    font-weight: 800;
    margin: 10px 0;
}

.hero p {
    color: #E0EADF;
    font-size: 15px;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.14);
    color: #E8F1E8;
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 11px;
    letter-spacing: 1px;
}

.notice {
    background: #EEF3EB;
    border-left: 4px solid #527D60;
    padding: 15px 19px;
    border-radius: 9px;
    margin-bottom: 28px;
}

.notice strong {
    color: #315C45;
}

.notice p {
    font-size: 13px;
    margin: 5px 0 0;
}

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #193B2D;
    margin-top: 28px;
    margin-bottom: 5px;
}

.section-subtitle {
    font-size: 14px;
    color: #829087;
    margin-bottom: 20px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E5EBE4;
    border-radius: 17px;
    padding: 8px;
}

div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #A7BDAA;
    border-radius: 15px;
    padding: 15px;
}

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

.stProgress > div > div > div {
    background-color: #527D60;
}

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

hr {
    border-color: #E3E9E1;
}

.footer {
    text-align: center;
    color: #89968B;
    font-size: 12px;
    padding-top: 30px;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">ARTIFICIAL INTELLIGENCE · DEEP LEARNING</div>
    <h1>SkinSight AI</h1>
    <p>
        Intelligent facial skin image classification powered by
        EfficientNet-B0 deep learning technology.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 4. EDUCATIONAL DISCLAIMER
# =========================================================

st.markdown("""
<div class="notice">
    <strong>Educational AI Demonstration</strong>
    <p>
        This application is not a medical diagnostic tool.
        Predictions should not replace professional medical assessment.
        The model assigns every image to one of its trained classes.
        Unrelated images may also receive high confidence scores.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 5. LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def resources():
    return load_bundle(Path(__file__).resolve().parent)


try:
    model, labels, transform = resources()

except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# =========================================================
# 6. IMAGE UPLOAD
# =========================================================

st.markdown(
    '<div class="section-title">01 — Upload an image</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Upload a clear facial skin photograph to begin analysis.'
    '</div>',
    unsafe_allow_html=True
)

upload = st.file_uploader(
    "Choose your facial photograph",
    type=["jpg", "jpeg", "png"],
    help="JPEG or PNG images up to 10 MB."
)


if upload:

    # =====================================================
    # 7. IMAGE VALIDATION
    # =====================================================

    try:
        if upload.size > 10 * 1024**2:
            raise ValueError("Image exceeds the 10 MB limit.")

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(io.BytesIO(upload.getvalue())) as im:

                if im.format not in {"PNG", "JPEG"}:
                    raise ValueError(
                        "Please upload a JPEG or PNG image."
                    )

                if im.width * im.height > 24_000_000:
                    raise ValueError(
                        "Image exceeds 24 megapixels."
                    )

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


    # =====================================================
    # 8. MODEL PREDICTION
    # =====================================================

    batch = transform(photo).unsqueeze(0)

    model.eval()

    with torch.no_grad():
        scores = model(batch).softmax(1)[0].tolist()

    ranked = pd.Series(
        scores,
        index=labels,
        name="Model probability"
    ).sort_values(ascending=False)

    predicted_class = ranked.index[0]
    confidence = float(ranked.iloc[0])


    # =====================================================
    # 9. ANALYSIS RESULTS
    # =====================================================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">02 — Analysis results</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(
        [1, 1.2],
        gap="large"
    )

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

            # Single-line HTML prevents Streamlit from
            # interpreting the HTML as a Markdown code block.

            prediction_card = (
                f'<div style="background:#EEF4EC;'
                f'padding:22px;border-radius:14px;margin:10px 0;">'
                f'<div style="color:#718376;font-size:12px;'
                f'text-transform:uppercase;letter-spacing:1px;">'
                f'PREDICTED CLASS</div>'
                f'<div style="color:#193B2D;font-size:30px;'
                f'font-weight:750;margin-top:8px;">'
                f'{predicted_class}</div></div>'
            )

            st.markdown(
                prediction_card,
                unsafe_allow_html=True
            )

            st.metric(
                "Model confidence",
                f"{confidence:.1%}"
            )

            st.caption(
                "Confidence represents the model's softmax output, "
                "not diagnostic certainty."
            )


    # =====================================================
    # 10. TOP 3 PREDICTIONS
    # =====================================================

    st.markdown(
        '<div class="section-title">'
        '03 — Prediction breakdown</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Compare the probabilities assigned to each trained class.'
        '</div>',
        unsafe_allow_html=True
    )

    for index, (name, value) in enumerate(
        ranked.head(3).items()
    ):

        col1, col2 = st.columns([3, 1])

        with col1:
            st.markdown(f"**{index + 1}. {name}**")

        with col2:
            st.markdown(
                f"<div style='text-align:right;"
                f"color:#315C45;font-weight:700;'>"
                f"{value:.1%}</div>",
                unsafe_allow_html=True
            )

        st.progress(float(value))


    # =====================================================
    # 11. GRAD-CAM VISUALIZATION
    # =====================================================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        '04 — Model visualization</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Explore image regions influencing the model prediction.'
        '</div>',
        unsafe_allow_html=True
    )

    if st.checkbox("Generate Grad-CAM visualization"):

        try:

            with st.spinner(
                "Generating model visualization..."
            ):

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

        except (
            RuntimeError,
            ValueError,
            AttributeError
        ) as error:

            st.warning(
                f"Grad-CAM unavailable: {error}"
            )


else:

    # =====================================================
    # 12. EMPTY STATE
    # =====================================================

    st.markdown("""
    <div style="background:white;border:1px solid #E5EBE4;
    border-radius:17px;padding:35px;text-align:center;
    margin-top:15px;">
        <div style="font-size:19px;color:#315C45;
        font-weight:750;">Ready for analysis</div>
        <p style="color:#87958A;font-size:14px;">
            Upload a facial skin photograph above to explore
            predictions and model visualizations.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <hr>
    <b>SkinSight AI</b><br>
    EfficientNet-B0 · PyTorch · Streamlit<br>
    Facial Skin Condition Recognition Project
</div>
""", unsafe_allow_html=True)
