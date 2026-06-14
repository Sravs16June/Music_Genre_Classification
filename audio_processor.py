import librosa
import numpy as np


class AudioProcessor:

    def extract_features(self, audio_path):

        try:

            # Load audio
            y, sr = librosa.load(
                audio_path,
                duration=30
            )

            # MFCC (20)
            mfcc = np.mean(
                librosa.feature.mfcc(
                    y=y,
                    sr=sr,
                    n_mfcc=20
                ),
                axis=1
            )

            # Chroma (12)
            chroma = np.mean(
                librosa.feature.chroma_stft(
                    y=y,
                    sr=sr
                ),
                axis=1
            )

            # Tempo → convert to float
            tempo, _ = librosa.beat.beat_track(
                y=y,
                sr=sr
            )

            tempo = np.array([
                float(tempo)
            ])

            # Spectral centroid
            spectral = np.array([
                np.mean(
                    librosa.feature.spectral_centroid(
                        y=y,
                        sr=sr
                    )
                )
            ])

            # Combine features
            features = np.concatenate(
                (
                    mfcc,
                    chroma,
                    tempo,
                    spectral
                )
            )

            return features

        except Exception as e:

            print(
                "Error:",
                str(e)
            )

            return None