from dataclasses import dataclass, field
import numpy as np
from fibnet.sim.message import Message
from fibnet.sim.topology import Topology

@dataclass
class Node:
    """Вузол кластера: buffer[r] — блок r градієнта, contrib[r] — множина вузлів, чиї внески вже враховано в цьому блоці"""
    id: int
    topo: Topology
    buffer: dict = field(default_factory=dict)
    contrib: dict = field(default_factory=dict)

    def load(self, vector):
        """Завантажує локальний градієнт: ділить на N блоків"""
        n = self.topo.n
        self.buffer = {r: p.copy() for r, p in enumerate(np.array_split(vector, n))}
        self.contrib = {r: frozenset({self.id}) for r in range(n)}

    def make_message(self, dst, block, kind, rnd):
        """Формує повідомлення з копією блока та множиною його внесків"""
        return Message(self.id, dst, block, kind, self.buffer[block].copy(), rnd,
                       self.contrib.get(block, frozenset()))

    def wipe(self):
        """Стирає весь вміст буфера"""
        self.buffer, self.contrib = {}, {}

    def receive(self, msg):
        b = msg.block
        if msg.kind == "reduce":
            if b not in self.buffer:
                self.buffer[b], self.contrib[b] = msg.payload.copy(), msg.contrib
            elif not (self.contrib[b] & msg.contrib):
                self.buffer[b] = self.buffer[b] + msg.payload
                self.contrib[b] = self.contrib[b] | msg.contrib
        else:
            self.buffer[b], self.contrib[b] = msg.payload.copy(), msg.contrib