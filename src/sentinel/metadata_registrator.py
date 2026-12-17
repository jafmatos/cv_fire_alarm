import datetime
import collections


class MetadataRegistrator:
    _frame_process_time_deque: collections.deque[float]

    _frame_width: int | None = None
    _frame_height: int | None = None
    _frame_process_time: float | None = None
    _is_detected: bool = False

    def __init__(self, frame_process_time_deque_length: int):
        self._frame_process_time_deque = collections.deque(maxlen=frame_process_time_deque_length)

    def register_frame_width(self, frame_width: int):
        self._frame_width = frame_width

    def register_frame_height(self, frame_height: int):
        self._frame_height = frame_height

    def register_frame_process_time(self, frame_process_time: float):
        self._frame_process_time_deque.append(frame_process_time)

    def register_is_detected(self, is_detected: bool):
        self._is_detected = is_detected

    def get_frame_width(self) -> int | None:
        return self._frame_width

    def get_frame_height(self) -> int | None:
        return self._frame_height

    def get_frame_process_time(self) -> float | None:
        frame_process_time_sequence = list(self._frame_process_time_deque)

        if len(frame_process_time_sequence) == 0:
            return None

        return sum(frame_process_time_sequence) / len(frame_process_time_sequence)

    def get_is_detected(self) -> bool:
        return self._is_detected

    def to_dict(self) -> dict:
        return {
            "frame_width": self.get_frame_width(),
            "frame_height": self.get_frame_height(),
            "frame_process_time": self.get_frame_process_time(),
            "is_detected": self.get_is_detected(),
        }

    def reset(self):
        self._frame_width = None
        self._frame_height = None
        self._frame_process_time = None
        self._is_detected = False
