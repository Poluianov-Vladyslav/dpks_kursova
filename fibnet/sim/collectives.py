from collections import Counter
from fibnet.routing.routing_alltoall import allgather_tree

def run_reduce_scatter_ft(nodes, net, topo, tree, ft=True):
    """Піднімає часткові суми до коренів блоків. При ft=True батько, що недоступний,
    замінюється сусідом із меншою глибиною; при ft=False передача просто губиться"""
    depth, pjump, dmax = tree
    n = topo.n
    done = set()
    for k in range(1, dmax + (dmax if ft else 0) + 1):
        L = max(dmax - k + 1, 1)
        chan, sends = Counter(), []
        for v in range(n):
            if v in net.dead_nodes:
                continue
            for r in list(nodes[v].buffer):
                if r == v or (v, r) in done:
                    continue
                d = (v - r) % n
                if depth[d] < L:
                    continue
                p = (v - pjump[d]) % n
                x = None
                if net.can_try(v, p) and (p, r) not in done:
                    x = p
                elif ft:
                    cands = [y for y in topo.neighbors(v)
                             if depth[(y - r) % n] < depth[d]
                             and net.can_try(v, y) and (y, r) not in done]
                    if cands:
                        x = min(cands, key=lambda y: chan[(v, y)])
                if x is not None:
                    chan[(v, x)] += 1
                    sends.append((v, x, r))
                elif not ft:
                    done.add((v, r))
        if not sends:
            if k >= dmax:
                break
            continue
        msgs = [nodes[u].make_message(x, r, "reduce", k) for u, x, r in sends]
        bad = {(m.src, m.dst, m.block) for m in net.deliver_round(nodes, msgs)}
        for u, x, r in sends:
            if (u, x, r) not in bad or not ft:
                done.add((u, r))

def run_allgather_ft(nodes, net, topo, tree=None, ft=True):
    """Розсилає блоки по дереву; при ft=True відсутній блок береться в живого сусіда"""
    depth, pjump, dmax = tree or allgather_tree(topo)
    n = topo.n
    for k in range(1, dmax + (2 * dmax if ft else 0) + 1):
        alive = [v for v in range(n) if v not in net.dead_nodes]
        existing = set()
        for v in alive:
            existing |= set(nodes[v].buffer)
        chan, sends, pending = Counter(), [], 0
        for v in alive:
            for r in existing - set(nodes[v].buffer):
                pending += 1
                d = (v - r) % n
                u = None
                if d != 0 and depth[d] <= k:
                    p = (v - pjump[d]) % n
                    if r in nodes[p].buffer and net.link_ok(p, v):
                        u = p
                if ft and u is None and (d == 0 or depth[d] <= k):
                    cands = [x for x in topo.neighbors(v)
                             if net.link_ok(x, v) and r in nodes[x].buffer]
                    if cands:
                        u = min(cands, key=lambda x: chan[(x, v)])
                if u is not None:
                    chan[(u, v)] += 1
                    sends.append((u, v, r))
        if pending == 0:
            break
        net.deliver_round(nodes, [nodes[u].make_message(v, r, "gather", k) for u, v, r in sends])

def finalize_reduce_scatter(nodes, net):
    """Після reduce-scatter кожен живий вузол лишає лише свій блок"""
    for v, node in nodes.items():
        if v in net.dead_nodes:
            continue
        if v in node.buffer:
            node.buffer, node.contrib = {v: node.buffer[v]}, {v: node.contrib[v]}
        else:
            node.buffer, node.contrib = {}, {}

def run_allreduce_ft(nodes, net, topo, ft=True):
    n = topo.n
    tree = allgather_tree(topo)
    net.reset_knowledge()
    t0, r0 = net.time, net.rounds
    run_reduce_scatter_ft(nodes, net, topo, tree, ft)
    finalize_reduce_scatter(nodes, net)
    run_allgather_ft(nodes, net, topo, tree, ft)

    alive = [v for v in range(n) if v not in net.dead_nodes]
    blocks = set()
    for v in alive:
        blocks |= set(nodes[v].buffer)
    full = sum(1 for v in alive if set(nodes[v].buffer) == blocks)
    size = {r: max(len(nodes[v].contrib.get(r, ())) for v in alive if r in nodes[v].buffer) for r in blocks}
    return {
        "time": net.time - t0,
        "rounds": net.rounds - r0,
        "blocks_lost": n - len(blocks),
        "full_frac": full / len(alive) if alive else 0,
        "contrib_frac": sum(size.values()) / (n * n),
    }