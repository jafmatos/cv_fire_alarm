from abc import abstractmethod

from cv2.typing import MatLike

from detection.sentinel.frame_processor import Detection


class BaseValueGetter:
    @abstractmethod
    def get_value(self, frame: MatLike, detection: Detection) -> float:
        pass