from detection.sentinel.frame_processor import Detection
from cv2.typing import MatLike
from abc import abstractmethod

class BaseAnnotator:
    @abstractmethod
    def annotate(frame: MatLike, detections: list[Detection]) -> MatLike:
        pass

    