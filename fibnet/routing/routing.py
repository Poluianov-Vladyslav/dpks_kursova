from collections import namedtuple

Result = namedtuple("Result", "path failed hops")

def _edge(a, b):
    return (a, b) if a < b else (b, a)

def route(topo, src, dst, dead_edges=frozenset(), dead_nodes=frozenset()):
    """ONE-TO-ONE: шукає шлях src -> dst, знаючи лише різницю номерів і набір стрибків"""
    if src in dead_nodes or dst in dead_nodes:
        return Result(None, 0, 0)

    jumps = topo.signed_steps()
    k_nodes, k_edges = set(), set()
    failed = hops = 0

    def sense_ports(a):
        """Вузол a бачить стан власних портів"""
        for j in jumps:
            e = _edge(a, topo.hop(a, j))
            if e in dead_edges:
                k_edges.add(e)

    def known_live(a):
        return [j for j in jumps if topo.hop(a, j) not in k_nodes
                and _edge(a, topo.hop(a, j)) not in k_edges]

    def score(a, j1):
        """Оцінка стрибка j1 з вузла a"""
        n1 = topo.hop(a, j1)
        r1 = abs(topo.delta(n1, dst))
        if r1 == 0:
            return (0, 0)
        r2 = min((abs(topo.delta(topo.hop(n1, j2), dst)) for j2 in known_live(n1)),
                 default=float("inf"))
        return (r2, r1)
    path, seen = [src], {src}
    while path[-1] != dst:
        cur = path[-1]
        sense_ports(cur)
        nxt = None
        while True:
            cands = [j for j in known_live(cur) if topo.hop(cur, j) not in seen]
            if not cands:
                break
            b = topo.hop(cur, min(cands, key=lambda j: score(cur, j)))
            if b in dead_nodes:
                k_nodes.add(b)
                failed += 1
                continue
            nxt = b
            break
        if nxt is None:
            if len(path) == 1:
                return Result(None, failed, hops)
            path.pop()
            hops += 1
            continue

        path.append(nxt)
        seen.add(nxt)
        hops += 1
    return Result(path, failed, hops)