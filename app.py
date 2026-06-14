import streamlit as st

from model.utils import load_data
from model.train import load_model

st.set_page_config(
    page_title="BERT Fake News Detection",
    layout="wide"
)

st.title(
    "📰 Fake News Detection using BERT"
)

st.markdown(
    "Transformer-based News Classification"
)

# Dataset Preview

try:

    df = load_data()

    st.subheader(
        "Dataset Preview"
    )

    st.dataframe(
        df.head()
    )

    dataset_size = len(df)

except:

    dataset_size = 0

    st.warning(
        "Dataset not found."
    )

# Load BERT

with st.spinner(
    "Loading BERT Model..."
):

    classifier = load_model()

st.success(
    "BERT Loaded Successfully"
)

# Prediction

st.subheader(
    "News Prediction"
)

news = st.text_area(
    "Enter News Article",
    height=250
)

if st.button(
    "Predict"
):

    if len(news) < 20:

        st.warning(
            "Please enter more text."
        )

    else:

        result = classifier(
            news[:512]
        )

        label = result[0]["label"]

        score = result[0]["score"]

        if label == "POSITIVE":

            st.success(
                f"✅ Real News ({score*100:.2f}%)"
            )

        else:

            st.error(
                f"❌ Fake News ({score*100:.2f}%)"
            )

# Metrics

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Dataset Size",
        dataset_size
    )

with col2:

    st.metric(
        "Model",
        "BERT"
    )

# Architecture

st.subheader(
    "Architecture"
)

st.code(
"""
Input Text
     ↓
BERT Tokenizer
     ↓
BERT Encoder
     ↓
Classification Head
     ↓
Prediction
"""
)

st.info(
    """
    BERT uses Self-Attention to understand context.

    Unlike RNNs and LSTMs, BERT processes
    all words simultaneously.
    """
)