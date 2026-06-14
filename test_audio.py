from audio_processor import AudioProcessor


processor = AudioProcessor()

path = "dataset/genres/pop/pop.00000.wav"

features = processor.extract_features(
    path
)

print(
    "Feature Length:",
    len(features)
)

print(
    features
)