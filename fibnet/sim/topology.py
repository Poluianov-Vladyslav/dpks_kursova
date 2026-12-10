from abc import ABC, abstractmethod
from fibnet.fib import steps_for


class Topology(ABC):
    name = "?"

    def __init__(self, n):
        self.n = n

    @abstractmethod
    def neighbors(self, i) -> frozenset: ...

    def degree(self, i):
        """Ступінь вузла i"""
        return len(self.neighbors(i))

    def edges(self):
        """Множина всіх каналів як пар без дублікатів"""
        return {(min(i, j), max(i, j)) for i in range(self.n) for j in self.neighbors(i)}

class FibCirculant(Topology):
    def __init__(self, n, rule="Ф3"):
        super().__init__(n)
        self.rule = rule
        self.name = f"Фібоначчі {rule}"
        self.steps = steps_for(rule, n)
        self._nb = [frozenset((i + sg * s) % n for s in self.steps for sg in (1, -1)) - {i} for i in range(n)]

    def neighbors(self, i):
        return self._nb[i]

    def delta(self, src, dst):
        """різниця у діапазоні -N/2, N/2"""
        d = (dst - src) % self.n
        return d - self.n if d > self.n // 2 else d

    def hop(self, i, signed_step):
        """Вузол, до якого веде знаковий стрибок signed_step з вузла i"""
        return (i + signed_step) % self.n

    def signed_steps(self):
        """Усі доступні стрибки: +s і -s"""
        out = []
        for s in self.steps:
            out.append(s)
            if 2 * s != self.n:
                out.append(-s)
        return out