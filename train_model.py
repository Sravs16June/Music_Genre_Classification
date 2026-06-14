import os
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier

from audio_processor import AudioProcessor


processor = AudioProcessor()

X = []
Y = []

DATASET = "dataset/genres"

print("Loading Dataset...")


for genre in os.listdir(DATASET):

    folder = os.path.join(
        DATASET,
        genre
    )

    if not os.path.isdir(folder):
        continue

    print("Processing:", genre)

    for file in os.listdir(folder):

        path = os.path.join(
            folder,
            file
        )

        try:

            features = processor.extract_features(
                path
            )

            if features is not None:

                X.append(
                    features
                )

                Y.append(
                    genre
                )

        except:

            pass


print()

print(
    "Songs Loaded:",
    len(X)
)

print(
    "Training Started..."
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(
    X,
    Y
)


os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/genre_model.pkl"
)

print()

print(
    "Training Complete"
)

print(
    "Model Saved"
)