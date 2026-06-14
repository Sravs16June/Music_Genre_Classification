# AI Music Genre Classification

## Overview

This project is an AI-powered Music Genre Classification and Music Analysis system developed using Machine Learning, Natural Language Processing, and Computer Vision.

The application allows users to upload:

* Audio files for genre prediction
* Lyrics files for sentiment analysis
* Album cover images for visual classification

The system combines multiple AI techniques into one interactive Streamlit web application.

---

## Features

###  Audio Genre Classification

Predicts music genre using extracted audio features:

* MFCC
* Chroma Features
* Tempo
* Spectral Centroid

Machine Learning Model:

* Random Forest Classifier

---

###  Lyrics Sentiment Analysis

Analyzes uploaded lyrics and predicts:

* Positive
* Neutral
* Negative

Technology:

* NLTK

---

###  Album Cover Classification

Classifies uploaded album cover images.

Technology:

* PyTorch
* ResNet

---

## Tech Stack

* Python
* Streamlit
* Scikit-learn
* Librosa
* NumPy
* NLTK
* PyTorch
* Matplotlib

---

## Project Structure

Music_Genre_Classification/

dataset/

models/

audio_processor.py

genre_classifier.py

image_processor.py

lyrics_processor.py

main.py

requirements.txt

README.md

---

## Run Project

Install libraries:

python -m pip install -r requirements.txt

Run:

python -m streamlit run main.py

