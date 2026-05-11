import sys
sys.path.append("src")

import sounddevice as sd
import numpy as np
import queue
import scipy.io.wavfile as wav
import time
import requests
import smtplib
from email.message import EmailMessage

from distress import predict_distress

def is_valid_audio(audio_chunk):
    rms = np.sqrt(np.mean(audio_chunk**2))
    variation = np.std(audio_chunk)

    print(f"RMS: {rms:.5f}, VAR: {variation:.5f}")

    # silence filter
    if rms < 0.01:
        return False

    # fan / constant noise filter
    if variation < 0.005:
        return False

    return True


# =========================
# CONFIG
# =========================
SAMPLE_RATE = 22050
DURATION = 3

q = queue.Queue()
history = []
high_count = 0
last_alert_time = 0

# =========================
# EMAIL CONFIG
# =========================

EMAIL = "bhoomic773@gmail.com"
PASSWORD = "jfycmbzgkmpbebve"
TO_EMAIL = "bpschaudhary28@gmail.com"

# =========================
# GEMINI CONFIG
# =========================

API_KEY = "AIzaSyArOV6cbx2Ip-KpoCWVLclGQIA3k7UB5f8"

# =========================
# CALLBACK
# =========================
def callback(indata, frames, time_info, status):
    q.put(indata.copy())

# =========================
# EMAIL ALERT
# =========================
def send_email(message):
    msg = EmailMessage()
    msg.set_content(message)
    msg["Subject"] = "🚨 Distress Alert"
    msg["From"] = EMAIL
    msg["To"] = TO_EMAIL

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(EMAIL, PASSWORD)
            server.send_message(msg)
        print("📧 Email Sent")
    except Exception as e:
        print("Email failed:", e)

# =========================
# GEMINI RESPONSE
# =========================
def get_ai_response():
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={API_KEY}"

    data = {
        "contents": [{
            "parts": [{
                "text": "A person is in distress. Give calm, supportive and actionable advice."
            }]
        }],
        "generationConfig": {
            "temperature": 0.4,
            "topP": 0.9
        }
    }

    response = requests.post(url, json=data)

    print("STATUS:", response.status_code)
    print("RAW RESPONSE:", response.text)

    result = response.json()

    return result["candidates"][0]["content"]["parts"][0]["text"]
# =========================
# MAIN LOOP
# =========================
def run():
    global high_count, last_alert_time

    print("🎤 VoiceShield running in background...")

    buffer = []

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):

        while True:
            data = q.get()
            buffer.extend(data.flatten())

            if len(buffer) >= SAMPLE_RATE * DURATION:

                audio_chunk = np.array(buffer[:SAMPLE_RATE * DURATION])
                buffer = buffer[SAMPLE_RATE * DURATION:]

                # =========================
                # SILENCE FILTER (ADD HERE)
                # =========================
                if not is_valid_audio(audio_chunk):
                    print("Silence / Noise")
                    continue

                wav.write("temp.wav", SAMPLE_RATE, audio_chunk)

                # =========================
                # CNN MODEL
                # =========================
                score, _ = predict_distress("temp.wav")

                # =========================
                # SMOOTHING
                # =========================
                history.append(score)
                if len(history) > 10:
                    history.pop(0)

                avg_score = sum(history) / len(history)

                # =========================
                # CONSECUTIVE DETECTION
                # =========================
                if score > 0.8:
                    high_count += 1
                else:
                    high_count = 0

                # =========================
                # DECISION
                # =========================
                decision = "Normal"

                if high_count >= 3:
                    decision = "Emergency"
                elif avg_score > 0.6:
                    decision = "High"
                elif avg_score > 0.4:
                    decision = "Mild"

                print(f"{decision} | Score: {avg_score:.2f}")

                # =========================
                # ALERT SYSTEM
                # =========================
                current_time = time.time()

                if decision == "Emergency" and (current_time - last_alert_time > 15):

                    print("🚨 EMERGENCY DETECTED")

                    # AI Response
                    ai_text = get_ai_response()
                    print("\n🧠 AI Support:\n", ai_text)

                    # Email Alert
                    send_email(f"Emergency detected!\nScore: {avg_score:.2f}\n\nAI Advice:\n{ai_text}")

                    last_alert_time = current_time


# =========================
# RUN
# =========================
if __name__ == "__main__":
    run()