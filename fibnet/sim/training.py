import numpy as np
from fibnet.sim.node import Node
from fibnet.sim.collectives import run_allgather_ft, run_allreduce_ft


def broadcast_weights(nodes, net, topo, root, weights):
    """ONE-TO-ALL: root тримає ваги як один блок, решта вузлів порожні"""
    for v in nodes:
        nodes[v].wipe()
    nodes[root].buffer = {root: weights.copy()}
    nodes[root].contrib = {root: frozenset({root})}
    t0, r0 = net.time, net.rounds
    run_allgather_ft(nodes, net, topo)
    got = sum(1 for v in nodes if v not in net.dead_nodes and root in nodes[v].buffer)
    return {"time": net.time - t0, "rounds": net.rounds - r0, "reached": got, "alive": topo.n - len(net.dead_nodes)}

def run_training(topo, net, steps, grad_size, t_comp, comp_ticks, seed=0, ft=True):
    n = topo.n
    rng = np.random.default_rng(seed)
    nodes = {i: Node(i, topo) for i in range(n)}
    history = []
    for step in range(steps):
        t_start = net.time
        net.idle(nodes, comp_ticks, t_comp)            # обчислення градієнтів

        catching = net.need_resync - net.dead_nodes    # відновлені, ще без ваг
        net.need_resync -= catching
        for v in range(n):
            if v in net.dead_nodes or v in catching:
                nodes[v].wipe()
            else:
                nodes[v].load(rng.normal(size=grad_size))

        st = run_allreduce_ft(nodes, net, topo, ft=ft)
        step_time = net.time - t_start
        history.append({"step": step, "tick": net.rounds, "time": net.time,
                        "alive": n - len(net.dead_nodes), "resynced": len(catching),
                        "ar_time": st["time"], "ar_rounds": st["rounds"],
                        "contrib_frac": st["contrib_frac"],
                        "blocks_lost": st["blocks_lost"],
                        "full_frac": st["full_frac"],
                        "efficiency": t_comp / step_time}) # частка часу кроку, витрачена на обчислення
    return history