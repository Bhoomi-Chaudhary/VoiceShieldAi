import librosa
import numpy as np

def extract_mel_spectrogram(file_path, max_len=128):
    # load audio
    audio, sr = librosa.load(file_path, duration=3)

    # create mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=128
    )

    # convert to log scale
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # # normalize
    # mel_db = (mel_db - np.mean(mel_db)) / np.std(mel_db)

    # ensure fixed size
    if mel_db.shape[1] < max_len:
        pad_width = max_len - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)))
    else:
        mel_db = mel_db[:, :max_len]

    return mel_db



