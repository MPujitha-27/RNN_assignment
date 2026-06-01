import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="🎬 Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

# =====================================
# LOAD MODEL
# =====================================

model = tf.keras.models.load_model(
    "models/rnn_model.h5"
)

# =====================================
# PARAMETERS
# =====================================

VOCAB_SIZE = 10000
MAX_LENGTH = 200

# =====================================
# WORD INDEX
# =====================================

word_index = imdb.get_word_index()

# =====================================
# TEXT PREPROCESSING
# =====================================

def encode_review(review):

    words = review.lower().split()

    encoded = []

    for word in words:

        idx = word_index.get(word)

        if idx is not None:

            idx += 3

            if idx < VOCAB_SIZE:

                encoded.append(idx)

            else:

                encoded.append(2)

        else:

            encoded.append(2)

    return pad_sequences(
        [encoded],
        maxlen=MAX_LENGTH
    )

# =====================================
# HEADER
# =====================================

st.title(
    "🎬 Movie Review Sentiment Analysis using RNN"
)

st.markdown("""
### 🤖 Recurrent Neural Network

This model predicts whether a movie review is:

😊 Positive

😞 Negative
""")

# =====================================
# METRICS SECTION
# =====================================

st.subheader(
    "📚 Dataset Information"
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Reviews",
    "50,000"
)

c2.metric(
    "Classes",
    "2"
)

c3.metric(
    "Vocabulary",
    "10,000"
)

# =====================================
# INPUT REVIEW
# =====================================

st.subheader(
    "✍️ Enter Movie Review"
)

review = st.text_area(
    "Enter Review",
    height=200
)

# =====================================
# PREDICT BUTTON
# =====================================

if st.button(
    "🚀 Predict Sentiment"
):

    if review.strip() == "":

        st.warning(
            "Please enter a review."
        )

    else:

        processed_review = encode_review(
            review
        )

        prediction = model.predict(
            processed_review,
            verbose=0
        )[0][0]

        positive_prob = (
            prediction * 100
        )

        negative_prob = (
            (1 - prediction) * 100
        )

        st.subheader(
            "🎯 Prediction Result"
        )

        if prediction >= 0.5:

            st.balloons()

            st.success(
                "😊 Positive Review"
            )

        else:

            st.error(
                "😞 Negative Review"
            )

        st.info(
            f"Confidence : {max(positive_prob, negative_prob):.2f}%"
        )

        # =========================
        # PROBABILITY CHART
        # =========================

        st.subheader(
            "📊 Sentiment Probability"
        )

        fig, ax = plt.subplots(
            figsize=(4,3)
        )

        ax.bar(

            ["Negative 😞",
             "Positive 😊"],

            [negative_prob,
             positive_prob]

        )

        ax.set_ylabel(
            "Probability (%)"
        )

        st.pyplot(fig)

# =====================================
# SAMPLE REVIEWS
# =====================================

st.markdown("---")

st.subheader(
    "📝 Example Reviews"
)

col1, col2 = st.columns(2)

with col1:

    st.success("""
This movie was amazing.
The acting was brilliant and
the storyline was excellent.
""")

with col2:

    st.error("""
This movie was boring.
The plot was weak and
the acting was terrible.
""")

# =====================================
# RNN ARCHITECTURE
# =====================================

st.markdown("---")

st.subheader(
    "🧠 RNN Architecture"
)

st.info("""
Embedding Layer
        ↓

SimpleRNN (64 Units)
        ↓

Dropout
        ↓

Dense (32 ReLU)
        ↓

Dense (1 Sigmoid)
        ↓

Sentiment Prediction
""")

# =====================================
# PROJECT INFO
# =====================================

st.markdown("---")

st.subheader(
    "📋 Project Information"
)

st.write("""
✅ Dataset: IMDB Movie Reviews

✅ Training Reviews: 25,000

✅ Testing Reviews: 25,000

✅ Total Reviews: 50,000

✅ Algorithm: RNN (SimpleRNN)

✅ Problem Type: Binary Classification

✅ Output:

• Positive 😊

• Negative 😞
""")