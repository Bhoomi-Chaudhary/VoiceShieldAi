import os
import shutil

# paths
source_dir = "../data/raw/audio_speech_actors_01-24"
target_dir = "../data/processed"

# mapping
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear"
}

# create folders if not exist
for emotion in emotion_map.values():
    os.makedirs(os.path.join(target_dir, emotion), exist_ok=True)

# loop through actors
for actor in os.listdir(source_dir):
    actor_path = os.path.join(source_dir, actor)

    for file in os.listdir(actor_path):
        if not file.endswith(".wav"):
            continue

        parts = file.split("-")
        emotion_code = parts[2]

        if emotion_code in emotion_map:
            emotion = emotion_map[emotion_code]

            src_file = os.path.join(actor_path, file)
            dst_file = os.path.join(target_dir, emotion, file)

            shutil.copy(src_file, dst_file)

print("✅ Dataset sorted successfully!")