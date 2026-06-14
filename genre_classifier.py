import joblib


class GenreClassifier:

    def __init__(self):

        self.model = joblib.load(
            "models/genre_model.pkl"
        )

    def predict_genre(
        self,
        audio_features
    ):

        features = audio_features.reshape(
            1,
            -1
        )

        genre = (
            self.model
            .predict(
                features
            )[0]
        )

        confidence = (
            max(
                self.model
                .predict_proba(
                    features
                )[0]
            )
        )

        return genre, confidence