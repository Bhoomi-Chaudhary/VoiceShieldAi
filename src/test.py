from preprocess import extract_mel_spectrogram

file = "../data/processed/angry/"  # go inside this folder and pick one file manually
file += "03-01-05-01-01-01-01.wav"

spec = extract_mel_spectrogram(file)

print("Shape:", spec.shape)