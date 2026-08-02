
import os
import tempfile
import threading
import subprocess
from gtts import gTTS

_lock = threading.Lock()  # prevent overlapping playback


def _play(path):
    subprocess.run(["afplay", path])
    os.remove(path)


def speak(text, blocking=False):
    """Convert text to speech and play it. Non-blocking by default —
    runs synthesis + playback in a background thread so it doesn't
    stall the tracking/hazard loop."""
    if not text:
        return

    def _worker():
        with _lock:
            try:
                tts = gTTS(text=text, lang="en")
                fd, path = tempfile.mkstemp(suffix=".mp3")
                os.close(fd)
                tts.save(path)
                _play(path)
            except Exception as e:
                print(f"[speaker] TTS failed: {e}")

    if blocking:
        _worker()
    else:
        threading.Thread(target=_worker, daemon=True).start()