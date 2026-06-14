import matplotlib.pyplot as plt


class Visualizer:

    def plot(
        self,
        genre,
        sentiment,
        cover
    ):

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

        fig = plt.figure(
            figsize=(8,5)
        )

        plt.bar(
            labels,
            values
        )

        plt.text(
            0,
            0.5,
            genre,
            ha="center"
        )

        plt.text(
            1,
            0.5,
            sentiment,
            ha="center"
        )

        plt.text(
            2,
            0.5,
            cover,
            ha="center"
        )

        return fig