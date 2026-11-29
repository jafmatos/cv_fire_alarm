import cv2
import numpy as np
from cv2.typing import MatLike

from detection.sentinel.frame_processor import Detection
from detection.sentinel.value_getters.base_value_getter import BaseValueGetter


class CentroidYValueGetter(BaseValueGetter):
    def get_value(self, frame: MatLike, detection: Detection) -> float:
        moments = cv2.moments(detection.mask.astype(np.uint8))

        if moments["m00"] == 0:
            return None

        centroid_y = moments["m01"] / moments["m00"]
        centroid_y_normalized = 1 - centroid_y / frame.shape[0]

        return centroid_y_normalized
