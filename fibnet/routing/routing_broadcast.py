def _edge(a, b):
    return (a, b) if a < b else (b, a)

def up_jump(topo, cur):
    jumps = topo.signed_steps()
    def score(j1):
        n1 = topo.hop(cur, j1)
        r1 = abs(topo.delta(n1, 0))
        if r1 == 0:
            return (0, 0)
        return (min(abs(topo.delta(topo.hop(n1, j2), 0)) for j2 in jumps), r1)
    return min(jumps, key=score)

def broadcast(topo, root, dead_edges=frozenset(), dead_nodes=frozenset()):
    """ONE-TO-ALL: розсилка з вузла root деревом, заданим up_jump."""
    n, jumps = topo.n, topo.signed_steps()
    if root in dead_nodes:
        return [], 0
    up = {}
    def parent(w):
        d = (w - root) % n
        if d not in up:
            up[d] = up_jump(topo, d)
        return (w + up[d]) % n
    def depth(w):
        k = 0
        while w != root:
            w, k = parent(w), k + 1
        return k
    dmax = max(depth(w) for w in range(n))

    have, frontier, rounds, timeouts, t = {root}, [root], [], 0, 0
    while True:
        t += 1
        before, sends = set(have), []
        for v in frontier:
            for j in jumps:
                w = (v + j) % n
                if w in have or parent(w) != v or _edge(v, w) in dead_edges:
                    continue
                if w in dead_nodes:
                    timeouts += 1
                    continue
                sends.append((v, w)); have.add(w)
        for w in range(n):
            if w in have or w in dead_nodes or t <= depth(w):
                continue
            for j in jumps:
                u = (w - j) % n
                if u in before and _edge(u, w) not in dead_edges:
                    sends.append((u, w)); have.add(w)
                    break
        if sends:
            rounds.append(sends)
        elif t > dmax:
            break
        frontier = [w for _, w in sends]
    return rounds, timeouts