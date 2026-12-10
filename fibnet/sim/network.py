from collections import defaultdict

class Network:
    def __init__(self, topo, alpha=5e-6, beta=8e-11, timeout=50e-6, failures=None):
        self.topo = topo
        self.alpha = alpha          # затримка кроку, с
        self.beta = beta            # с на байт
        self.timeout = timeout      # виявлення мертвого сусіда, с
        self.failures = failures
        self.dead_nodes, self.dead_edges = set(), set()
        self.time, self.rounds, self.timeouts = 0.0, 0, 0
        self.need_resync = set()    # відновлені вузли без ваг
        self.known_pairs = set()    # (відправник, одержувач), що вже виявлені мертвими

    @staticmethod
    def _edge(a, b):
        return (a, b) if a < b else (b, a)

    def link_ok(self, a, b):
        """Чи може дійти передача a -> b"""
        return (b in self.topo.neighbors(a)
                and a not in self.dead_nodes and b not in self.dead_nodes
                and self._edge(a, b) not in self.dead_edges)

    def can_try(self, a, b):
        """a спробує надіслати b"""
        return (b in self.topo.neighbors(a) and a not in self.dead_nodes
                and self._edge(a, b) not in self.dead_edges
                and (a, b) not in self.known_pairs)

    def reset_knowledge(self):
        """Забуває, хто кого виявив мертвим"""
        self.known_pairs = set()

    def deliver_round(self, nodes, messages):
        """Один синхронний раунд. Повертає список недоставлених повідомлень."""
        if self.failures:
            down, up = self.failures.step(self.rounds)
            self.dead_nodes = self.failures.dead_nodes
            self.dead_edges = self.failures.dead_edges
            for v in down:
                nodes[v].wipe()
            self.need_resync |= set(up)

        load = defaultdict(int)
        failed, delivered = [], []
        dead_receiver = False
        for m in messages:
            # Таймаут нараховується, лише коли відправник вперше пише мертвому вузлові
            # через цілий канал; наступні спроби цього відправника тієї ж операції безкоштовні.
            if (m.dst in self.topo.neighbors(m.src) and m.dst in self.dead_nodes
                    and self._edge(m.src, m.dst) not in self.dead_edges
                    and (m.src, m.dst) not in self.known_pairs):
                self.known_pairs.add((m.src, m.dst))
                dead_receiver = True
                self.timeouts += 1
            if self.link_ok(m.src, m.dst):
                load[(m.src, m.dst)] += m.size
                delivered.append(m)
            else:
                failed.append(m)
        for m in delivered:
            nodes[m.dst].receive(m)
        # Час раунду визначає найбільш завантажений канал
        busiest = max(load.values(), default=0)
        self.time += self.alpha + busiest * self.beta + (self.timeout if dead_receiver else 0)
        self.rounds += 1
        return failed

    def idle(self, nodes, ticks, seconds):
        """Обчислення: відмови тривають `ticks` тактів, час зростає на `seconds`."""
        t0 = self.time
        for _ in range(ticks):
            self.deliver_round(nodes, [])
        self.time = t0 + seconds