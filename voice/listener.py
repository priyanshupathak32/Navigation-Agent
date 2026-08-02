# voice/listener.py
import sounddevice as sd
import numpy as np
import whisper
import threading
import queue
from pynput import keyboard

SAMPLE_RATE = 16000
PTT_KEY = keyboard.Key.space

_recording = []
_is_recording = False
_stream = None

_audio_queue = queue.Queue(maxsize=1)
_model = None
_listener = None


def _load_model():
    global _model
    print("[listener] loading whisper model (base)...")
    _model = whisper.load_model("base")
    print("[listener] model ready")


def _transcribe_worker(on_text=None):
    while True:
        audio = _audio_queue.get()
        if audio is None:
            break
        print("[listener] transcribing...")
        result = _model.transcribe(audio, fp16=False, language="en")
        text = result["text"].strip()
        print(f"[listener] heard: \"{text}\"")
        if on_text:
            on_text(text)


def _on_press(key):
    global _is_recording, _stream
    if key == PTT_KEY and not _is_recording:
        _is_recording = True
        _recording.clear()
        print("[listener] recording...")
        _stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32',
                                  callback=_audio_callback)
        _stream.start()


def _on_release(key):
    global _is_recording, _stream
    if key == PTT_KEY and _is_recording:
        _is_recording = False
        _stream.stop()
        _stream.close()
        if not _recording:
            print("[listener] no audio captured — check mic permission "
                  "(System Settings > Privacy & Security > Microphone) "
                  "or hold the key longer")
            return
        audio = np.concatenate(_recording, axis=0).flatten()
        print(f"[listener] stopped, captured {len(audio)/SAMPLE_RATE:.2f}s")

        if not _audio_queue.full():
            _audio_queue.put(audio)
        else:
            print("[listener] still transcribing previous clip, dropped this one")


def _audio_callback(indata, frames, time, status):
    _recording.append(indata.copy())


def start(on_text=None):
    """Start the PTT listener as background threads. Call once from main.py.
    on_text: optional callback(str) invoked with each transcription result.
    """
    global _listener
    _load_model()
    worker = threading.Thread(target=_transcribe_worker, args=(on_text,), daemon=True)
    worker.start()

    _listener = keyboard.Listener(on_press=_on_press, on_release=_on_release)
    _listener.daemon = True
    _listener.start()
    print("[listener] ready — hold SPACE to talk")


def stop():
    if _listener:
        _listener.stop()
    _audio_queue.put(None)


if __name__ == "__main__":
    try:
        start(on_text=lambda t: None)
        while True:
            pass
    except KeyboardInterrupt:
        print("\n[listener] shutting down")
        stop()