import collections

from cv2.typing import MatLike

from detection.sentinel.frame_processor import Detection


class PreRecorder:
    pre_recorded_deque: collections.deque[tuple[MatLike, list[Detection]]]

    def __init__(self, num_frames: int):
        self.pre_recorded_deque = collections.deque(maxlen=num_frames)

    def write(self, frame: MatLike, detections: list[Detection]):
        self.pre_recorded_deque.append((frame, detections))

    def clear(self):
        self.pre_recorded_deque.clear()

    def get_frames(self) -> list[tuple[MatLike, list[Detection]]]:
        return list(self.pre_recorded_deque)
