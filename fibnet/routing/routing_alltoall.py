from collections import Counter
from fibnet.routing.routing_broadcast import up_jump

def allgather_tree(topo, balance=True):
    """Дерево кореня 0. Повертає (depth, pjump, dmax)
    pjump[d] = стрибок від батька до d (знаковий)"""
    n, jumps = topo.n, topo.signed_steps()
    up = {d: up_jump(topo, d) for d in range(1, n)}
    depth = {0: 0}
    def get(d):
        """Глибина вузла d"""
        if d not in depth:
            depth[d] = get((d + up[d]) % n) + 1
        return depth[d]
    for d in range(1, n):
        get(d)
    dmax = max(depth.values())
    load = [Counter() for _ in range(dmax)]
    pjump = {}
    for d in sorted(range(1, n), key=lambda x: (depth[x], x)):
        k = depth[d]
        if balance:
            cands = [j for j in jumps if depth.get((d - j) % n) == k - 1]
            j = min(cands, key=lambda j: load[k - 1][j])
        else:
            j = -up[d]
        load[k - 1][j] += 1
        pjump[d] = j
    return depth, pjump, dmax

def allgather_plan(topo, balance=True):
    depth, pjump, dmax = allgather_tree(topo, balance)
    per_round = [Counter() for _ in range(dmax)]
    for d, j in pjump.items():
        per_round[depth[d] - 1][j] += 1
    return dmax, per_round

def allgather_time(per_round, alpha, beta, m):
    return sum(alpha + max(c.values()) * m * beta for c in per_round if c)

def _edge(a, b):
    return (a, b) if a < b else (b, a)

def allgather_exec(topo, dead_edges=frozenset(), dead_nodes=frozenset(), balance=True):
    n = topo.n
    depth, pjump, dmax = allgather_tree(topo, balance)
    alive = [v for v in range(n) if v not in dead_nodes]
    have = {v: {v} for v in alive}
    nb = {v: {u for u in topo.neighbors(v)
              if u not in dead_nodes and _edge(u, v) not in dead_edges}
          for v in alive}
    missing = [(r, v) for r in alive for v in alive if r != v]
    L, repairs, k = [], 0, 0
    while missing:
        k += 1
        sends, still, chan = [], [], Counter()
        for r, v in missing:
            d = (v - r) % n
            if depth[d] > k: # черга ще не настала
                still.append((r, v))
                continue
            u = (v - pjump[d]) % n # батько за деревом
            if not (u in nb[v] and r in have[u]): # ремонт
                cands = [x for x in nb[v] if r in have[x]]
                u = min(cands, key=lambda x: chan[(x, topo.delta(x, v))]) if cands else None
                if u is not None:
                    repairs += 1
            if u is None:
                still.append((r, v))
            else:
                sends.append((r, v))
                chan[(u, topo.delta(u, v))] += 1
        for r, v in sends: # застосовуємо після збору
            have[v].add(r)
        if sends:
            L.append(max(chan.values()))
        elif k >= dmax:
            break
        missing = still
    timeouts = sum(1 for v in alive for w in topo.neighbors(v)
                   if w in dead_nodes and _edge(v, w) not in dead_edges)
    return {"L": L, "timeouts": timeouts, "repairs": repairs,
            "missing": len(missing), "have": have}