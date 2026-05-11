"""
test_model.py  —  Run this from your project root to test distress detection.

Usage:
    python test_model.py
"""

import sys
import os
sys.path.append("src")

import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav

# ── Silence check (same as app.py) ───────────────────────────────────────────
def is_valid_audio(audio_chunk):
    rms = np.sqrt(np.mean(audio_chunk ** 2))
    variation = np.std(audio_chunk)
    return rms >= 0.01 and variation >= 0.005


# ── Record a fresh clip from mic ──────────────────────────────────────────────
def record_clip(duration=4, sample_rate=22050, filename="test_recording.wav"):
    print(f"\n🎤 Recording for {duration} seconds... SPEAK NOW")
    audio = sd.rec(int(duration * sample_rate),
                   samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    audio = audio.flatten()
    wav.write(filename, sample_rate, audio)
    print(f"✅ Saved to {filename}")
    return filename, audio


# ── Score a single wav file ───────────────────────────────────────────────────
def score_file(filepath):
    from distress import predict_distress

    if not os.path.exists(filepath):
        print(f"  ⚠️  File not found: {filepath}")
        return None

    try:
        sr, data = wav.read(filepath)
        if data.dtype != np.float32:
            data = data.astype(np.float32) / np.iinfo(data.dtype).max
        if not is_valid_audio(data):
            print(f"  ⚠️  Skipped (silence/noise): {filepath}")
            return None

        score, probs = predict_distress(filepath)

        label_map = {0: "neutral", 1: "happy", 2: "sad", 3: "angry", 4: "fear"}
        top_emotion = label_map[int(np.argmax(probs))]

        print(f"  📊 Score      : {score:.3f}")
        print(f"  🎭 Top emotion: {top_emotion} ({probs[np.argmax(probs)]:.2%})")
        print(f"  📈 All probs  : { {label_map[i]: f'{probs[i]:.2%}' for i in range(len(probs))} }")

        if score < 0.3:
            verdict = "🟢 Normal"
        elif score < 0.6:
            verdict = "🟡 Mild Distress"
        elif score < 0.8:
            verdict = "🟠 High Distress"
        else:
            verdict = "🔴 Emergency"

        print(f"  🚨 Decision   : {verdict}")
        return score

    except Exception as e:
        print(f"  ❌ Error processing {filepath}: {e}")
        return None


# ── Scan a folder for wav files ───────────────────────────────────────────────
def scan_folder(folder):
    wavs = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".wav"):
                wavs.append(os.path.join(root, f))
    return wavs


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("       VoiceShield — Distress Detection Tester")
    print("=" * 55)

    # ── 1. Scan for existing wav files ────────────────────────────────────────
    search_dirs = ["src", ".", "outputs"]
    found_wavs = []
    for d in search_dirs:
        if os.path.exists(d):
            found_wavs += scan_folder(d)

    # Filter out temp/cache files
    skip_names = {"temp.wav"}
    valid_wavs = [w for w in found_wavs
                  if os.path.basename(w).lower() not in skip_names
                  and os.path.getsize(w) > 10_000]  # skip tiny/empty files

    if valid_wavs:
        print(f"\n📁 Found {len(valid_wavs)} usable .wav file(s):\n")
        for i, w in enumerate(valid_wavs):
            print(f"  [{i+1}] {w}")

        print("\n" + "-" * 55)
        for w in valid_wavs:
            print(f"\n🔍 Testing: {os.path.basename(w)}")
            score_file(w)
    else:
        print("\n⚠️  No usable .wav files found (temp/cache files skipped).")

    # ── 2. Live recording tests ───────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  🎙️  Live Recording Tests")
    print("=" * 55)

    scenarios = [
        ("Normal / calm voice",   "rec_normal.wav"),
        ("Stressed / angry voice", "rec_stress.wav"),
        ("Fearful / panicked voice", "rec_fear.wav"),
    ]

    results = []
    for label, filename in scenarios:
        print(f"\n{'─'*55}")
        print(f"Scenario: {label}")
        input("  Press Enter when ready to record...")
        filepath, audio = record_clip(duration=4, filename=filename)
        print(f"\n  Results for [{label}]:")
        score = score_file(filepath)
        if score is not None:
            results.append((label, score))

    # ── 3. Summary ────────────────────────────────────────────────────────────
    if results:
        print("\n" + "=" * 55)
        print("  📋 Summary")
        print("=" * 55)
        for label, score in results:
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            print(f"  {label[:25]:<25} |{bar}| {score:.2f}")

        scores = [s for _, s in results]
        print(f"\n  Lowest  score : {min(scores):.3f}")
        print(f"  Highest score : {max(scores):.3f}")
        print(f"  Range         : {max(scores) - min(scores):.3f}  "
              f"{'✅ Good separation' if max(scores) - min(scores) > 0.3 else '⚠️  Low separation — model may need retraining'}")

    print("\n✅ Test complete.")


if __name__ == "__main__":
    main()
