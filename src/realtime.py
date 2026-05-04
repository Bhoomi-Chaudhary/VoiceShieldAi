import sounddevice as sd
import numpy as np
import queue
import librosa
# import whisper
from distress import predict_distress, personalized_decision
import scipy.io.wavfile as wav

q = queue.Queue()
history = []
high_count = 0


SAMPLE_RATE = 22050
DURATION = 3  # seconds

# whisper_model = whisper.load_model("base")

def callback(indata, frames, time, status):
    q.put(indata.copy())

def is_speech(audio_chunk, sr=22050):
    # compute spectrogram
    S = np.abs(librosa.stft(audio_chunk))
    freqs = librosa.fft_frequencies(sr=sr)

    # focus on speech frequency range (300–3400 Hz)
    speech_band = S[(freqs >= 300) & (freqs <= 3400)]

    # total energy vs speech-band energy
    total_energy = np.sum(S)
    speech_energy = np.sum(speech_band)

    if total_energy == 0:
        return False

    ratio = speech_energy / total_energy

    # threshold
    return ratio > 0.5




def record_and_analyze():
    print("🎤 Listening...")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
        audio_buffer = []

        while True:
            data = q.get()
            audio_buffer.extend(data.flatten())

            if len(audio_buffer) >= SAMPLE_RATE * DURATION:
                audio_chunk = np.array(audio_buffer[:SAMPLE_RATE * DURATION])
                # normalize audio (improves detection)
                audio_chunk = audio_chunk / (np.max(np.abs(audio_chunk)) + 1e-6)
                audio_buffer = audio_buffer[SAMPLE_RATE * DURATION:]


                # save temp file
                wav.write("src/temp.wav", SAMPLE_RATE, audio_chunk)
                # =========================
                # SPEECH DETECTION (LIBROSA)
                # =========================
                if not is_speech(audio_chunk):
                    yield 0.0, "No Speech"
                    continue

                # =========================
                # CNN OUTPUT
                # =========================
                score, _ = predict_distress("src/temp.wav")

                # =========================
                # TEMPORAL SMOOTHING
                # =========================
                history.append(score)

                if len(history) > 10:
                    history.pop(0)

                avg_score = sum(history) / len(history)

# =========================
# CONSECUTIVE HIGH DETECTION
# =========================
                global high_count
                try:
                    high_count
                except NameError:
                    high_count = 0

                if score > 0.8:
                    high_count += 1
                else:
                    high_count = 0

                # =========================
# FINAL DECISION
# =========================
                if high_count >= 3:
                    decision_result = "Emergency Alert 🚨"
                elif avg_score > 0.65:
                    decision_result = "High Distress"
                elif avg_score > 0.45:
                    decision_result = "Mild Distress"
                else:
                    decision_result = "Normal"

                yield avg_score, decision_result
