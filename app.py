from pathlib import Path
import io
import warnings

import pandas as pd
from PIL import Image
import streamlit as st
import torch

from inference import gradcam, load_bundle, rgb

st.set_page_config(page_title="Facial skin condition demo")
st.title("Facial skin condition demo")
st.info("Educational demonstration only. A prediction is not a medical diagnosis or medical advice. "
        "A qualified clinician should assess skin concerns.")
st.caption("The model assigns every upload to one of its training classes. An unrelated condition or "
           "an image outside the training population can still receive a high score.")


@st.cache_resource
def resources():
    return load_bundle(Path(__file__).resolve().parent)


try:
    model, labels, transform = resources()
except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
    st.error(f"Open the extracted deployment ZIP with its model and both JSON files. {error}")
    st.stop()

upload = st.file_uploader("Upload one facial skin photo (JPEG or PNG, up to 10 MB)",
                          type=["jpg", "jpeg", "png"])
if upload:
    try:
        if upload.size > 10 * 1024**2:
            raise ValueError("File exceeds 10 MB")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(upload.getvalue())) as im:
                if im.format not in {"PNG", "JPEG"} or im.width * im.height > 24_000_000:
                    raise ValueError("Choose a JPEG or PNG under 24 megapixels")
                im.verify()
            with Image.open(io.BytesIO(upload.getvalue())) as im:
                photo = rgb(im)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        st.error(f"Unable to read image. {error}")
        st.stop()
    st.image(photo, caption="Uploaded image", width=320)
    batch = transform(photo).unsqueeze(0)
    with torch.no_grad():
        scores = model(batch).softmax(1)[0].tolist()
    ranked = pd.Series(scores, index=labels, name="Model probability").sort_values(ascending=False)
    st.subheader(ranked.index[0])
    st.write(f"Model confidence: {ranked.iloc[0]:.1%}")
    st.table(ranked.head(3).map(lambda value: f"{value:.1%}"))
    st.bar_chart(ranked)
    if st.checkbox("Show Grad-CAM"):
        try:
            st.image(gradcam(model, batch, labels.index(ranked.index[0])),
                     caption="Influence on the model score within the cropped input. "
                             "This heatmap does not localize a medical condition.")
        except (RuntimeError, ValueError, AttributeError) as error:
            st.info(f"Grad-CAM unavailable for this image. {error}")

