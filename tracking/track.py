import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import logging
import threading
import queue
import time

from ultralytics import YOLO
from hazard.scorer import hazard_score, aggregate_score
from vision.describer import SceneDescriber
from config import MODEL_PATH, CAMERA_SOURCE, ALERT_THRESHOLD, WINDOW_TITLE, MIN_CONFIDENCE, PERIODIC_DESCRIPTION_INTERVAL
from rag import store

log = logging.getLogger(__name__)

DESCRIPTION_COOLDOWN = 3.0
BEEP_COOLDOWN = 2.0

def _beep():
    os.system("afplay /System/Library/Sounds/Ping.aiff")

def _description_worker(describer, frame_queue):
    """Persistent thread — processes one frame at a time."""
    while True:
        frame = frame_queue.get()
        if frame is None:
            break
        try:
            text = describer.describe(frame)
            log.info("SCENE: %s", text)
            store.add(text)
        except Exception as e:
            log.warning("Description failed: %s", e)

def run():
    describer = SceneDescriber()
    try:
        describer.load()  # load before tracking starts
    except Exception as e:
        log.error("Failed to load SceneDescriber: %s", e)
        return

    frame_queue = queue.Queue(maxsize=1)
    worker = threading.Thread(
        target=_description_worker,
        args=(describer, frame_queue),
        daemon=True
    )
    worker.start()

    try:
        model = YOLO(MODEL_PATH)
        log.info("Model loaded: %s", MODEL_PATH)
    except Exception as e:
        log.error("Failed to load model: %s", e)
        return

    try:
        results = model.track(source=CAMERA_SOURCE, stream=True)
    except Exception as e:
        log.error("Failed to open source %s: %s", CAMERA_SOURCE, e)
        return

    log.info("Tracking started — press 'q' in the window to quit.")

    last_described = 0.0
    last_beeped = 0.0


    for result in results:
        objects = []

        for box in result.boxes:
            conf = round(box.conf.item(), 2)
            if conf < MIN_CONFIDENCE:
                continue
            class_id    = int(box.cls.item())
            x1, y1, x2, y2 = box.xyxy[0]
            pixel_width = int(x2 - x1)
            cls_name    = model.names[class_id]
            score       = hazard_score(cls_name, pixel_width)
            objects.append((cls_name, pixel_width))

            if result.boxes.id is not None and box.id is not None:
                track_id = int(box.id.item())
                log.info("%s | ID: %d | conf: %.2f | hazard: %.2f", cls_name, track_id, conf, score)
            else:
                log.info("%s | conf: %.2f | hazard: %.2f", cls_name, conf, score)

        scene_score = aggregate_score(objects)
        log.info("SCENE SCORE: %.2f", scene_score)

        now = time.time()
        if scene_score > ALERT_THRESHOLD:
            if now - last_beeped >= BEEP_COOLDOWN:
                threading.Thread(target=_beep, daemon=True).start()
                last_beeped = now
            if now - last_described >= DESCRIPTION_COOLDOWN:
                try:
                    frame_queue.put_nowait(result.orig_img.copy())
                    last_described = now
                except queue.Full:
                    pass  # inference still running, skip this frame

        # Periodic description independent of hazard score — keeps the RAG
        # knowledge base populated even when nothing has crossed
        # ALERT_THRESHOLD, so voice queries always have something recent
        # to answer from.
        elif now - last_described >= PERIODIC_DESCRIPTION_INTERVAL:
            try:
                frame_queue.put_nowait(result.orig_img.copy())
                last_described = now
            except queue.Full:
                pass  # inference still running, skip this frame

        cv2.imshow(WINDOW_TITLE, result.plot())
        if cv2.waitKey(1) & 0xFF == ord("q"):
            log.info("Quit signal received.")
            break

    frame_queue.put(None)  # shut down worker
    cv2.destroyAllWindows()