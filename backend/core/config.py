import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COURT_W = 6.1
COURT_L = 13.4

COURT_CORNERS_2D = np.float32([
    [0.0, 0.0],
    [COURT_W, 0.0],
    [COURT_W, COURT_L],
    [0.0, COURT_L],
])

COURT_SEGMENTS = [
    (0.0, 0.0, COURT_W, 0.0),
    (COURT_W, 0.0, COURT_W, COURT_L),
    (COURT_W, COURT_L, 0.0, COURT_L),
    (0.0, COURT_L, 0.0, 0.0),
    (0.46, 0.0, 0.46, COURT_L),
    (5.64, 0.0, 5.64, COURT_L),
    (0.0, 6.7, COURT_W, 6.7),
    (0.0, 4.72, COURT_W, 4.72),
    (0.0, 8.68, COURT_W, 8.68),
    (3.05, 0.0, 3.05, 4.72),
    (3.05, 8.68, 3.05, COURT_L),
    (0.0, 0.76, COURT_W, 0.76),
    (0.0, 12.64, COURT_W, 12.64),
]

YOLO_MODEL_PATH = os.path.join(BASE_DIR, "yolov8n-pose.pt")
COURT_MODEL_PATH = os.path.join(BASE_DIR, "court_kpt.pt")
SHUTTLE_MODEL_PATH = os.path.join(BASE_DIR, "shuttle_det.pt")
MAX_PHYSICAL_KMH = 450.0
MAX_JOBS = 20