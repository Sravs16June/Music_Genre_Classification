from audio_processor import AudioProcessor
from genre_classifier import GenreClassifier


processor = AudioProcessor()

classifier = GenreClassifier()


path = "dataset/genres/pop/pop.00005.wav"

features = processor.extract_features(
    path
)

genre = classifier.predict_genre(
    features
)

print()

print(
    "Predicted Genre:"
)

print(
    genre
)