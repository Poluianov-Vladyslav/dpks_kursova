from dataclasses import dataclass
import numpy as np

@dataclass
class Message:
    """Повідомлення в мережі: один блок градієнта від src до dst"""
    src: int
    dst: int
    block: int
    kind: str
    payload: np.ndarray
    rnd: int
    contrib: frozenset = frozenset()

    @property
    def size(self):
        return self.payload.nbytes