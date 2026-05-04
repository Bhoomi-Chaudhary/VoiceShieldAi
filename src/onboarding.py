import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav

SAMPLE_RATE = 22050

def record_sample(filename, duration=5):
    print(f"Recording {filename}...")
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    wav.write(filename, SAMPLE_RATE, audio)
    print("Done!")

def onboarding():
    print("Step 1: Speak normally")
    record_sample("normal.wav", 5)

    print("Step 2: Speak with slight stress")
    record_sample("stress.wav", 5)

    print("Onboarding complete")



# =========================
# PROFILE GENERATION
# =========================
from distress import predict_distress
import json
import os

def generate_profile():
    # use the files you just recorded
    normal_score, _ = predict_distress("normal.wav")
    stress_score, _ = predict_distress("stress.wav")

    profile = {
        "baseline": float(normal_score),
        "stress_level": float(stress_score)
    }

    # ensure outputs folder exists
    os.makedirs("../outputs", exist_ok=True)

    with open("../outputs/user_profile.json", "w") as f:
        json.dump(profile, f, indent=4)

    print("📁 Profile saved:", profile)



if __name__ == "__main__":
    onboarding()
    generate_profile()