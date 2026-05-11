# app.py

import sys
sys.path.append("src")

import streamlit as st
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import requests
import smtplib
import time
from email.message import EmailMessage

from distress import predict_distress

from dotenv import load_dotenv
import os
load_dotenv()

# =========================
# CONFIG — fill these in
# =========================
SAMPLE_RATE = 22050
DURATION = 3

EMAIL = os.getenv("EMAIL")
PASSWORD = os.getenv("PASSWORD")
TO_EMAIL = os.getenv("TO_EMAIL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# =========================
# HELPERS
# =========================
def is_valid_audio(audio_chunk):
    rms = np.sqrt(np.mean(audio_chunk ** 2))
    variation = np.std(audio_chunk)
    if rms < 0.01:
        return False
    if variation < 0.005:
        return False
    return True


def send_email_alert(message: str):
    msg = EmailMessage()
    msg.set_content(message)
    msg["Subject"] = "🚨 Distress Alert"
    msg["From"] = EMAIL
    msg["To"] = TO_EMAIL
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(EMAIL, PASSWORD)
            server.send_message(msg)
        return True
    except Exception as e:
        st.warning(f"Email failed: {e}")
        return False


def get_gemini_response() -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
    )
    data = {
        "contents": [{
            "parts": [{
                "text": "A person is in distress. Give calm, supportive and actionable advice."
            }]
        }],
        "generationConfig": {"temperature": 0.4, "topP": 0.9},
    }
    try:
        response = requests.post(url, json=data, timeout=10)
        response.raise_for_status()
        result = response.json()
        return result["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        return f"(AI response unavailable: {e})"


# =========================
# CORE GENERATOR
# Yields (score, decision, avg_score) tuples
# =========================
def record_and_analyze():
    """
    Generator that records audio in DURATION-second chunks and
    yields (raw_score, decision, avg_score) for each valid chunk.
    Stops when st.session_state["monitoring"] is False.
    """
    import queue

    q: queue.Queue = queue.Queue()
    history: list[float] = []
    high_count = 0
    buffer: list[float] = []

    def callback(indata, frames, time_info, status):
        q.put(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
        while st.session_state.get("monitoring", False):
            try:
                data = q.get(timeout=1.0)
            except Exception:
                continue

            buffer.extend(data.flatten())

            if len(buffer) < SAMPLE_RATE * DURATION:
                continue

            audio_chunk = np.array(buffer[: SAMPLE_RATE * DURATION])
            buffer = buffer[SAMPLE_RATE * DURATION :]

            if not is_valid_audio(audio_chunk):
                yield None, "No Speech", 0.0
                continue

            wav.write("temp.wav", SAMPLE_RATE, audio_chunk.astype(np.float32))

            score, _ = predict_distress("temp.wav")

            history.append(score)
            if len(history) > 10:
                history.pop(0)
            avg_score = sum(history) / len(history)

            if score > 0.8:
                high_count += 1
            else:
                high_count = 0

            if high_count >= 3:
                decision = "Emergency"
            elif avg_score > 0.6:
                decision = "High"
            elif avg_score > 0.4:
                decision = "Mild"
            else:
                decision = "Normal"

            yield score, decision, avg_score


# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="VoiceShield AI", page_icon="🛡️", layout="centered")
st.title("🛡️ VoiceShield AI")
st.caption("Real-time distress detection from voice")

# Session state initialisation
if "monitoring" not in st.session_state:
    st.session_state["monitoring"] = False
if "last_alert_time" not in st.session_state:
    st.session_state["last_alert_time"] = 0

col1, col2 = st.columns(2)
with col1:
    start = st.button("▶ Start Monitoring", use_container_width=True,
                       disabled=st.session_state["monitoring"])
with col2:
    stop = st.button("⏹ Stop Monitoring", use_container_width=True,
                      disabled=not st.session_state["monitoring"])

if start:
    st.session_state["monitoring"] = True
    st.rerun()

if stop:
    st.session_state["monitoring"] = False
    st.info("Monitoring stopped.")

# Live dashboard placeholders
status_box   = st.empty()
score_box    = st.empty()
decision_box = st.empty()
ai_box       = st.empty()
alert_box    = st.empty()

# =========================
# MONITORING LOOP
# =========================
if st.session_state.get("monitoring", False):
    status_box.success("🎤 Listening…")

    for score, decision, avg_score in record_and_analyze():
        if decision == "No Speech":
            score_box.empty()
            decision_box.info("🔇 No speech / silence detected")
            continue

        # Score display
        score_box.metric(
            label="Average Distress Score",
            value=f"{avg_score:.2f}",
            delta=f"raw: {score:.2f}",
        )

        # Decision badge
        colour = {
            "Normal":    "success",
            "Mild":      "warning",
            "High":      "warning",
            "Emergency": "error",
        }.get(decision, "info")

        getattr(decision_box, colour)(f"Decision: **{decision}**")

        # Emergency path
        if decision == "Emergency":
            current_time = time.time()
            if current_time - st.session_state["last_alert_time"] > 15:
                st.session_state["last_alert_time"] = current_time

                with st.spinner("Getting AI support message…"):
                    ai_text = get_gemini_response()

                ai_box.info(f"🧠 **AI Support:**\n\n{ai_text}")

                sent = send_email_alert(
                    f"Emergency detected!\nScore: {avg_score:.2f}\n\nAI Advice:\n{ai_text}"
                )
                if sent:
                    alert_box.error("🚨 Emergency alert email sent!")
                else:
                    alert_box.warning("🚨 Emergency detected — email could not be sent.")

        # Let Streamlit breathe
        time.sleep(0.05)








        