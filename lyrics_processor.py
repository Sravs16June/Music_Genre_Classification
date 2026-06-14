import nltk

from nltk.sentiment import SentimentIntensityAnalyzer


class LyricsProcessor:

    def __init__(self):

        nltk.download(
            "vader_lexicon"
        )

        self.model = (
            SentimentIntensityAnalyzer()
        )

    def analyze_sentiment(
        self,
        text
    ):

        score = (
            self.model
            .polarity_scores(
                text
            )
        )

        compound = (
            score[
                "compound"
            ]
        )

        if compound > 0.05:

            return "Positive"

        elif compound < -0.05:

            return "Negative"

        return "Neutral"