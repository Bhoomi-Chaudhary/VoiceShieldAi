# VoiceShield 🛡️
> Real-time audio distress detection powered by a CNN model and Gemini AI — no user interaction required.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![Gemini](https://img.shields.io/badge/Gemini-1.5--Flash-green)

---

## What is VoiceShield?

VoiceShield is a passive voice monitoring system that continuously listens to ambient audio, detects emotional distress using a trained CNN, and automatically triggers an AI-generated support response and email alert — without any user input.

Built as a lightweight, edge-deployable prototype targeting scenarios where visual monitoring fails or user-initiated systems are unavailable.

---

## Pipeline

```
Microphone → Signal Validation → Mel-Spectrogram → CNN Model → Distress Score → Decision Engine → Gemini API + Email Alert
```

| Stage | Detail |
|---|---|
| Audio capture | 3-second chunks at 22050 Hz |
| Signal validation | RMS < 0.01 → silence rejected / Variance < 0.005 → noise rejected |
| Feature extraction | 128×128 Mel-spectrogram |
| Model | 4-layer CNN, 489K parameters, ~2MB |
| Distress scoring | Emotion-weighted score across 5 classes |
| Emergency trigger | 3 consecutive chunks scoring > 0.8 |
| AI response | Gemini 1.5 Flash (temp=0.4, top-p=0.9) |
| Alert | Email via SMTP + console output |

---

## Model Performance

Trained on RAVDESS .

| Metric | Value |
|---|---|
| Test Accuracy | 74% |
| Macro F1 | 0.71 |
| Weighted F1 | 0.72 |
| Test Samples | 212 |

**Per-class F1:** Neutral 0.82 · Angry 0.80 · Sad 0.71 · Fear 0.70 · Happy 0.50

---

## Project Structure

```
VoiceShield/
├── src/
│   ├── distress.py        # distress scoring + model inference
│   ├── model.py           # CNN architecture
│   ├── dataset.py         # dataset loader
│   ├── preprocess.py      # mel-spectrogram extraction
│   ├── train.py           # original training script
│   ├── evaluate.py        # evaluation + metrics
│   ├── alert.py           # email alert module
│   ├── realtime.py        # real-time audio loop
│   └── onboarding.py      # user baseline calibration
├── outputs/
│   ├── best_model.keras   # trained model (best val_accuracy)
│   └── model.h5           # final epoch model
├── app.py                 # Streamlit UI
├── launcher.py            # PyInstaller entry point
├── main.py                # CLI version
├── voiceshield.spec       # PyInstaller build spec
└── requirements.txt
```

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/VoiceShield.git
cd VoiceShield
```

### 2. Create environment and install dependencies
```bash
conda create -n voiceshield python=3.10
conda activate voiceshield
pip install -r requirements.txt
```

### 3. Add your credentials

Open `app.py` (Streamlit) or `main.py` (CLI) and fill in:
```python
EMAIL          = "your_gmail@gmail.com"
PASSWORD       = "your_app_password"   # Gmail App Password, not your login password
TO_EMAIL       = "receiver@gmail.com"
GEMINI_API_KEY = "your_gemini_api_key"
```

> **Gmail App Password:** Google Account → Security → 2-Step Verification → App Passwords

> **Gemini API Key:** [Google AI Studio](https://aistudio.google.com/app/apikey)

### 4. Run

**Streamlit UI:**
```bash
streamlit run app.py
```

**CLI (background mode):**
```bash
python main.py
```

---

## Desktop App (Windows)

A standalone Windows executable — no Python installation required.

**[⬇️ Download VoiceShield v1.0](https://github.com/Bhoomi-Chaudhary/VoiceShieldAi/releases/download/v1.0/VoiceShield.zip)**

1. Download and unzip `VoiceShield.zip`
2. Open `VoiceShield/` folder
3. Double-click `VoiceShield.exe`

> Add your credentials in `app.py` before building the exe.  
> To rebuild: `python -m PyInstaller voiceshield.spec`

---

## Retrain the Model

```bash
cd src
python train.py
```

Dataset expected at `../data/processed/` with subfolders per emotion class:
```
data/processed/
├── neutral/
├── calm/
├── happy/
├── sad/
├── angry/
└── fear/
```

To sort raw RAVDESS data into this structure:
```bash
python src/sort_dataset.py
```

---

## Limitations

- Trained on acted speech (RAVDESS) — domain gap with real distress audio
- Audio-only input — no visual context
- Windows executable only in current build
- Internet required for Gemini API and email alerts

---

## Future Scope

| Phase | Target |
|---|---|
| Phase 1 | Real-world dataset training + domain adaptation |
| Phase 2 | TensorFlow Lite conversion + Raspberry Pi / mobile deployment |
| Phase 3 | IoT integration with smart surveillance infrastructure |
| Phase 4 | Multi-modal fusion — audio + video distress analysis |

---

## Tech Stack

- **Model:** TensorFlow / Keras CNN
- **Audio:** librosa, sounddevice, scipy
- **UI:** Streamlit
- **AI:** Google Gemini 1.5 Flash
- **Alerts:** smtplib (Gmail SMTP)
- **Deployment:** PyInstaller (Windows exe)

---

## Academic Context

Developed as part of AI project coursework — B.Tech Year 2, Term 2.  
Dataset: [RAVDESS](https://zenodo.org/record/1188976) — Livingstone & Russo (2018).
