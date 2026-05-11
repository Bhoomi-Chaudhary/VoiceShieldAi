import os
import sys
import json
import numpy as np
import tensorflow as tf
from preprocess import extract_mel_spectrogram


# ── Path helper (works both normally and inside PyInstaller exe) ──────────────
def resource_path(*parts):
    """
    Resolve a path relative to:
      - the _MEIPASS temp folder when running as a PyInstaller exe
      - the project root (two levels up from src/) when running normally
    """
    if hasattr(sys, "_MEIPASS"):
        base = sys._MEIPASS
    else:
        # src/distress.py → go up one level to project root
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, *parts)


# ── Emotion → distress weights ────────────────────────────────────────────────
DISTRESS_MAP = {
    0: 0.1,  # neutral/calm
    1: 0.2,  # happy
    2: 0.6,  # sad
    3: 0.8,  # angry
    4: 1.0   # fear
}

# ── Load model ────────────────────────────────────────────────────────────────
_model_path = resource_path("outputs", "best_model.keras")
print(f"[distress] Loading model from: {_model_path}")
model = tf.keras.models.load_model(_model_path, compile=False)


# ── Decision logic ────────────────────────────────────────────────────────────
def decision(score):
    if score < 0.3:
        return "Normal"
    elif score < 0.6:
        return "Mild Distress"
    elif score < 0.8:
        return "High Distress"
    else:
        return "Emergency Alert 🚨"


def predict_distress(file_path):
    spec = extract_mel_spectrogram(file_path)
    spec = np.expand_dims(spec, axis=0)

    probs = model.predict(spec, verbose=0)[0]

    # weighted distress score
    distress_score = sum(probs[i] * DISTRESS_MAP[i] for i in range(len(probs)))

    return distress_score, probs


# ── Personalised decision ─────────────────────────────────────────────────────
def load_profile():
    profile_path = resource_path("outputs", "user_profile.json")
    try:
        with open(profile_path) as f:
            return json.load(f)
    except Exception:
        return None


def personalized_decision(score):
    profile = load_profile()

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
