import joblib
import os

from sklearn.metrics import accuracy_score

from audio_processor import AudioProcessor


processor = AudioProcessor()

model = joblib.load(
    "models/genre_model.pkl"
)

X = []
Y = []

for genre in os.listdir(
    "dataset/genres"
):

    folder = os.path.join(
        "dataset/genres",
        genre
    )

    if not os.path.isdir(folder):
        continue

    for file in os.listdir(
        folder
    )[:20]:

        path = os.path.join(
            folder,
            file
        )

        f = processor.extract_features(
            path
        )

        if f is not None:

            X.append(
                f
            )

            Y.append(
                genre
            )


pred = model.predict(
    X
)

print()

print(
    "Accuracy:"
)

print(
    accuracy_score(
        Y,
        pred
    )
)