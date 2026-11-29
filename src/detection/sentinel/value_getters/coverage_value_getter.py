import cv2
import numpy as np
from cv2.typing import MatLike

from detection.sentinel.frame_processor import Detection
from detection.sentinel.value_getters.base_value_getter import BaseValueGetter


class CoverageValueGetter(BaseValueGetter):
    def get_value(self, frame: MatLike, detection: Detection) -> float:
        frame_area = frame.shape[0] * frame.shape[1]

        moments = cv2.moments(detection.mask.astype(np.uint8))

        if moments["m00"] == 0:
            return None

        coverage_normalized = moments["m00"] / frame_area

        return coverage_normalized
