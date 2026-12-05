from abc import abstractmethod

from detection.sentinel.frame_processor import Detection


class BaseTracker:
    @abstractmethod
    def update(self, detections: list[Detection]) -> list[Detection]:
        pass

    def get_current_track_ids(self) -> list[str]:
        pass

    def reset(self) -> None:
        pass