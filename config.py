# Hazard model
REAL_WIDTHS  = {"car": 1.8, "person": 0.5, "bicycle": 0.6}  # metres
FOCAL_LENGTH = 615          # pixels — recalibrate per camera
DANGER_SCORES = {"car": 8, "person": 2, "bicycle": 3}

# Alert
ALERT_THRESHOLD = 5.0
ALERT_SOUND = "/System/Library/Sounds/Ping.aiff"

# Periodic scene description — runs independent of hazard alerts, so the
# RAG knowledge base always has something recent for voice queries to draw
# on, even when nothing has crossed ALERT_THRESHOLD yet.
PERIODIC_DESCRIPTION_INTERVAL = 8.0  # seconds

# Model & source
MODEL_PATH    = "yolov8n.pt"
CAMERA_SOURCE = 0           # 0 = default webcam; swap for video path
WINDOW_TITLE  = "Navigation Agent"

MIN_CONFIDENCE = 0.25