from typing import Literal
from detection.sentinel.frame_processor import Detection
from cv2.typing import MatLike
import collections

import numpy as np

from detection.sentinel.temporal_filters.base_temporal_filter import BaseTemporalFilter
from detection.sentinel.value_getters.base_value_getter import BaseValueGetter


class LinearRegressionTemporalFilter(BaseTemporalFilter):
    mode: Literal["absolute", "relative"]
    value_getter: BaseValueGetter
    growth: float

    def __init__(self, deque_length: int, growth: float, value_getter: BaseValueGetter, mode: Literal["absolute", "relative"] = "absolute"):
        super().__init__(deque_length=deque_length)

        self.mode = mode
        self.growth = growth
        self.value_getter = value_getter

    def _median(self, id: str):
        if id not in self.deques:
            return 0

        return np.median(np.array(list(self.deques[id])))

    def _slope(self, id: str):
        if id not in self.deques:
            return None

        if len(self.deques[id]) < 2:
            return None

        deque = self.deques[id]

        if self.mode == "absolute":
            slope, _initial_height = np.polyfit(range(len(deque)), list(deque), 1)

            return slope

        first_value = self.deques[id][0]

        if first_value <= 0:
            return None

        normalized_deque = np.array(list(self.deques[id])) / first_value

        slope, _initial_height = np.polyfit(range(len(normalized_deque)), list(normalized_deque), 1)

        return slope

    def from_getter(self, frame: MatLike, detection: Detection) -> float | None:
        return self.value_getter.get_value(frame, detection)
        
    def append(self, id: str, value: float | None):
        if id not in self.deques:
            self.deques[id] = collections.deque(maxlen=self.deque_length)

        if value is None:
            self.deques[id].append(self._median(id))
        else:
            self.deques[id].append(value)

    def validate(self, id: str):
        slope = self._slope(id)

        if slope is None:
            return False

        return slope >= self.growth
