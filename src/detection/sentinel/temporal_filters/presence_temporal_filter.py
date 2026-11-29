from detection.sentinel.temporal_filters.base_temporal_filter import BaseTemporalFilter


class PresenceTemporalFilter(BaseTemporalFilter):
    threshold: float

    def __init__(
        self, deque_length: int, threshold: float
    ):
        super().__init__(deque_length)
        super().initialize()

        self.threshold = threshold

    def append(self, value: bool):
        self.deques[BaseTemporalFilter._default_id].append(value)

    def clear(self):
        self.deques[BaseTemporalFilter._default_id].clear()

    def validate(self) -> bool:
        deque_length = len(self.deques[BaseTemporalFilter._default_id])
        deque_sum = sum(self.deques[BaseTemporalFilter._default_id])

        if deque_length != self.deques[BaseTemporalFilter._default_id].maxlen:
            return False

        return deque_sum >= deque_length * self.threshold
        