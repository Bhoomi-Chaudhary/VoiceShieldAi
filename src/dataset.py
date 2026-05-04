import os
import numpy as np
from preprocess import extract_mel_spectrogram

emotion_map = {
    "neutral": 0,
    "calm": 0,
    "happy": 1,
    "sad": 2,
    "angry": 3,
    "fear": 4
}

def load_dataset(data_path):
    X, y = [], []

    for emotion in os.listdir(data_path):
        emotion_path = os.path.join(data_path, emotion)

        if emotion not in emotion_map:
            continue

        for file in os.listdir(emotion_path):
            file_path = os.path.join(emotion_path, file)

            spec = extract_mel_spectrogram(file_path)
            X.append(spec)
            y.append(emotion_map[emotion])

    return np.array(X), np.array(y)