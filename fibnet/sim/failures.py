import math
import random

def per_tick(prob, ticks):
    return 1 - (1 - prob) ** (1 / ticks)

class FailureModel:
    def __init__(self, topo, node_p=0.0, edge_p=0.0, node_repair=20, edge_repair=10,
                 random_repair=False, seed=None, scheduled=None):
        self.topo = topo
        self.node_p, self.edge_p = node_p, edge_p
        self.node_repair, self.edge_repair = node_repair, edge_repair
        self.random_repair = random_repair
        self.rng = random.Random(seed)
        self.edges = sorted(topo.edges())
        self.node_until, self.edge_until = {}, {}
        self.scheduled = scheduled or {}
        self.log = []

    @property
    def dead_nodes(self):
        """Множина вузлів, що зараз не працюють"""
        return set(self.node_until)

    @property
    def dead_edges(self):
        """Множина каналів, що зараз не працюють"""
        return set(self.edge_until)

    def _duration(self, mean):
        if not self.random_repair:
            return mean
        return max(1, math.ceil(self.rng.expovariate(1 / mean)))

    def step(self, tick):
        """Оновлює стан на початку такту, повертає (впали, відновились) серед вузлів"""
        went_down, came_up = [], []
        # 1) відновлення: усе, чий термін ремонту минув, повертається до роботи
        for table, kind in ((self.node_until, "node"), (self.edge_until, "edge")):
            for x in [x for x, until in table.items() if until <= tick]:
                del table[x]
                self.log.append((tick, kind, x, "up"))
                if kind == "node":
                    came_up.append(x)
        # 2) випадкові відмови вузлів (лише живих)
        for v in range(self.topo.n):
            if v not in self.node_until and self.rng.random() < self.node_p:
                self.node_until[v] = tick + self._duration(self.node_repair)
                self.log.append((tick, "node", v, "down"))
                went_down.append(v)
        # 3) заплановані відмови вузлів
        for v in self.scheduled.get(tick, []):
            if v not in self.node_until:
                self.node_until[v] = tick + self._duration(self.node_repair)
                self.log.append((tick, "node", v, "down"))
                went_down.append(v)
        # 4) випадкові відмови каналів
        for e in self.edges:
            if e not in self.edge_until and self.rng.random() < self.edge_p:
                self.edge_until[e] = tick + self._duration(self.edge_repair)
                self.log.append((tick, "edge", e, "down"))
        return went_down, came_up