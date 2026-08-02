import logging
from tracking.track import run
from voice import listener
from tts.speaker import speak
from rag.query_engine import answer as rag_answer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

def handle_voice_query(text):
    logging.info(f"[voice] query received: {text}")
    response = rag_answer(text)
    logging.info(f"[rag] response: {response}")
    speak(response)

if __name__ == "__main__":
    listener.start(on_text=handle_voice_query)
    try:
        run()
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()