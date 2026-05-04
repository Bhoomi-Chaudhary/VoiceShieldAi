import numpy as np
import tensorflow as tf
from preprocess import extract_mel_spectrogram


# emotion weights
DISTRESS_MAP = {
    0: 0.1,  # neutral/calm
    1: 0.2,  # happy
    2: 0.6,  # sad
    3: 0.8,  # angry
    4: 1.0   # fear
}

# load model
model = tf.keras.models.load_model("outputs/best_model.keras",compile=False)

def decision(score):
    thresholds = {
        "normal": 0.3,
        "mild": 0.6,
        "high": 0.8
    }

    if score < thresholds["normal"]:
        return "Normal"
    elif score < thresholds["mild"]:
        return "Mild Distress"
    elif score < thresholds["high"]:
        return "High Distress"
    else:
        return "Emergency Alert 🚨"


def predict_distress(file_path):
    spec = extract_mel_spectrogram(file_path)
    spec = np.expand_dims(spec, axis=0)

    probs = model.predict(spec)[0]

    # weighted distress score
    distress_score = sum(probs[i] * DISTRESS_MAP[i] for i in range(len(probs)))

    return distress_score, probs


# =========================
# PERSONALIZED DECISION
# =========================
import json

def load_profile():
    try:
        with open("outputs/user_profile.json") as f:
            return json.load(f)
    except:
        return None

def personalized_decision(score):
    profile = load_profile()

    # fallback if no profile
    if not profile:
        return decision(score)

    baseline = profile["baseline"]

    if score < baseline + 0.1:
        return "Normal"
    elif score < baseline + 0.3:
        return "Mild Distress"
    elif score < baseline + 0.5:
        return "High Distress"
    else:
        return "Emergency Alert 🚨"