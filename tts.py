from gtts import gTTS
import os
import time


OUTPUT_DIR = "tts_outputs"

def speak_text(text, lang="en"):
    if not text or not text.strip():
        return None

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp = int(time.time() * 1000)
    filename = f"tts_{timestamp}_{lang}.mp3"
    filepath = os.path.join(OUTPUT_DIR, filename)

    # Generate TTS
    tts = gTTS(text=text, lang=lang)
    tts.save(filepath)

    # Play audio (blocking)
    # winsound.PlaySound(filepath, winsound.SND_FILENAME) # Removed for cross-platform compatibility

    return filepath

