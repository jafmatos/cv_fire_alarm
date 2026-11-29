from abc import abstractmethod
from collections.abc import Callable

import numpy as np
from cv2.typing import MatLike

from detection.sentinel.annotators.base_annotator import BaseAnnotator
from detection.sentinel.frame_processor import Detection


class BaseDetectionEvaluator:
    name: str
    show: bool
    annotator: BaseAnnotator | None
    on_detected: Callable[[list[Detection]], None]
    on_not_detected: Callable[[], None]
    is_reactive: bool

    def __init__(
        self,
        name: str,
        annotator: BaseAnnotator | None,
        on_detected: Callable[[list[Detection]], None],
        on_not_detected: Callable[[], None],
        show: bool = False,
        is_reactive: bool = True
    ):
        self.name = name
        self.show = show
        self.annotator = annotator
        self.on_detected = on_detected
        self.on_not_detected = on_not_detected
        self.is_reactive = is_reactive

    def disable_reaction(self):
        self.is_reactive = False

    @abstractmethod
    def assimilate(
        self, frame: MatLike, detections: list[Detection], raw_output: np.ndarray
    ) -> bool:
        pass

    @property
    @abstractmethod
    def is_object_currently_detected(self) -> bool:
        pass

    @abstractmethod
    def reset(self):
        pass