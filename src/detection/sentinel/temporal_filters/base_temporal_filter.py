import collections
from abc import abstractmethod


class IdentifierNotFoundException(Exception):
    def __init__(self, identifier: str) -> None:
        super().__init__(f"Identificador '{identifier}' não encontrado")


class BaseTemporalFilter:
    _default_id: str = "default"
    deques: dict[str, collections.deque]
    deque_length: int

    def __init__(self, deque_length: int):
        self.deques = {}
        self.deque_length = deque_length

    def initialize(self, id: str = _default_id) -> None:
        self.deques[id] = collections.deque(maxlen=self.deque_length)

    def is_full(self, id: str = _default_id) -> bool:
        if id not in self.deques:
            raise IdentifierNotFoundException(id)

        return len(self.deques[id]) >= self.deque_length

    def is_empty(self, id: str = _default_id) -> bool:
        if id not in self.deques:
            raise IdentifierNotFoundException(id)

        return len(self.deques[id]) == 0

    def get_identifiers(self) -> list[str]:
        return list(self.deques.keys())

    def remove(self, id: str) -> None:
        if id not in self.deques:
            raise IdentifierNotFoundException(id)

        del self.deques[id]

    def clear(self, id: str | None = None):
        if id is None:
            self.deques.clear()

            return

        if id not in self.deques:
            raise IdentifierNotFoundException(id)

        self.deques[id].clear()

    @abstractmethod
    def append(self, value) -> None:
        pass

    @abstractmethod
    def validate(self) -> bool:
        pass
