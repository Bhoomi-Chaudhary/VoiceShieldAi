# VoiceShield

AI-based real-time distress detection system using audio signals.

## Features

- Real-time microphone monitoring
- CNN-based distress detection
- Noise filtering (RMS + variance)
- Generative AI support (Gemini API)
- Email alert system

## How it works

Microphone → Audio Processing → CNN Model → Decision → Alert + AI Response

## Setup

1. Install dependencies:

    pip install -r requirements.txt


2. Add your credentials in main.py:
- EMAIL
- PASSWORD (App Password)
- API_KEY (Gemini)

3. Run:
    python main.py


## Notes

- Runs locally (requires microphone)
- Designed for safety monitoring systems
- Can be extended to IoT / surveillance systems

## Future Work

- Camera integration
- Embedded deployment
- Mobile app version