import streamlit as st
import matplotlib.pyplot as plt

from audio_processor import AudioProcessor
from genre_classifier import GenreClassifier
from lyrics_processor import LyricsProcessor
from image_processor import ImageProcessor


# -------------------------
# Initialize Models
# -------------------------

audio_model = AudioProcessor()

genre_model = GenreClassifier()

lyrics_model = LyricsProcessor()

image_model = ImageProcessor()


# -------------------------
# Visualization
# -------------------------

def plot_results(
    genre,
    sentiment,
    cover
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    labels = [
        "Genre",
        "Sentiment",
        "Cover"
    ]

    values = [
        1,
        1,
        1
    ]

    ax.bar(
        labels,
        values
    )

    ax.text(
        0,
        0.5,
        genre,
        ha="center"
    )

    ax.text(
        1,
        0.5,
        sentiment,
        ha="center"
    )

    ax.text(
        2,
        0.5,
        cover,
        ha="center"
    )

    ax.set_ylim(
        0,
        1
    )

    return fig


# -------------------------
# UI
# -------------------------

st.title(
    "🎵 AI Music Analyzer"
)

st.write(
    "Upload Audio + Lyrics + Album Cover"
)


audio = st.file_uploader(
    "Upload Song (.wav)",
    type=[
        "wav"
    ]
)

lyrics = st.file_uploader(
    "Upload Lyrics (.txt)",
    type=[
        "txt"
    ]
)

cover = st.file_uploader(
    "Upload Album Cover",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


genre = None
sentiment = None
cover_result = None


# -------------------------
# Audio Prediction
# -------------------------

if audio:

    with open(
        "temp.wav",
        "wb"
    ) as f:

        f.write(
            audio.getbuffer()
        )

    st.audio(
        audio
    )

    try:

        features = (
            audio_model
            .extract_features(
                "temp.wav"
            )
        )

        genre, confidence = (
            genre_model
            .predict_genre(
                features
            )
        )

        st.success(
            f"🎵 Genre: {genre}"
        )

        st.info(
            f"Confidence: {confidence*100:.2f}%"
        )

    except Exception as e:

        st.error(
            str(e)
        )


# -------------------------
# Lyrics Analysis
# -------------------------

if lyrics:

    try:

        text = (
            lyrics
            .read()
            .decode(
                "utf-8"
            )
        )

        sentiment = (
            lyrics_model
            .analyze_sentiment(
                text
            )
        )

        st.success(
            f"📝 Sentiment: {sentiment}"
        )

    except Exception as e:

        st.error(
            str(e)
        )


# -------------------------
# Cover Classification
# -------------------------

if cover:

    with open(
        "cover.jpg",
        "wb"
    ) as f:

        f.write(
            cover.getbuffer()
        )

    st.image(
        cover,
        width=250
    )

    try:

        cover_result = (
            image_model
            .classify_cover(
                "cover.jpg"
            )
        )

        st.success(
            f"🖼 Cover Style: {cover_result}"
        )

    except Exception as e:

        st.error(
            str(e)
        )


# -------------------------
# Dashboard
# -------------------------

if (
    genre
    and sentiment
    and cover_result
):

    st.subheader(
        "📊 Final Dashboard"
    )

    chart = plot_results(
        genre,
        sentiment,
        cover_result
    )

    st.pyplot(
        chart
    )


st.markdown(
    "---"
)

st.caption(
    "Built using ML + NLP + Computer Vision"
)