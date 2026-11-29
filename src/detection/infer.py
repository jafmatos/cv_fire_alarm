import numpy as np
from ultralytics.engine.results import Masks
import cv2
from detection.config import OUTPUT_DIR
from detection.config import INPUT_DIR
from detection.config import WEIGHTS_PATH

from ultralytics import YOLO

# model = YOLO("yolov8s-seg.pt")
model = YOLO(WEIGHTS_PATH)
# model = YOLO("/home/jos/Desktop/Machine Learning/Deep Learning/03_Ultralytics_YOLO/runs/fire_alarm_v2/weights/best.pt")

results = model.predict(
    source=INPUT_DIR,
    # source="http://192.168.1.10:81/stream",
    stream=True,
    # show=True,
    verbose=False,
    conf=0.6,
    save=True,
    project=OUTPUT_DIR,
    name="infer",
    exist_ok=True,
)

for result in results:
    pass