import csv
import os
import numpy as np
from fibnet.sim.topology import FibCirculant
from fibnet.sim.node import Node
from fibnet.sim.network import Network
from fibnet.sim.failures import FailureModel, per_tick
from fibnet.sim.training import broadcast_weights, run_training
from fibnet.sim.collectives import run_allreduce_ft

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = str(ROOT / "results" / "ch3")
os.makedirs(OUT, exist_ok=True)

ALPHA, BETA = 5e-6, 8e-11
T_COMP, COMP_TICKS = 1e-3, 10
RULE = "Ф3"


def save(name, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------- Експеримент 0: ONE-TO-ALL початкових ваг ----------
def exp_broadcast():
    rows = []
    for n in (16, 64, 256, 512):
        t = FibCirculant(n, RULE)
        nodes = {i: Node(i, t) for i in range(n)}
        net = Network(t, ALPHA, BETA)
        r = broadcast_weights(nodes, net, t, root=0, weights=np.arange(8.0))
        assert r["reached"] == r["alive"] == n
        rows.append({"N": n, **r})
        print(f"[E0] broadcast N={n}: раундів {r['rounds']}, час {r['time']:.3e} с")
    save("e0_broadcast.csv", rows)


# ---------- Експеримент 1: час all-reduce від N і розміру повідомлення, без відмов ----------
def allreduce_once(n, msg_bytes):
    t = FibCirculant(n, RULE)
    net = Network(t, ALPHA, BETA * msg_bytes / (8 * n))
    nodes = {i: Node(i, t) for i in range(n)}
    rng = np.random.default_rng(0)
    for i in nodes:
        nodes[i].load(rng.normal(size=n))
    st = run_allreduce_ft(nodes, net, t)
    assert st["contrib_frac"] == 1 and st["blocks_lost"] == 0
    return st["time"], st["rounds"]

def exp_time_vs_n(sizes=(16, 32, 64, 128, 256, 100, 300, 512)):
    rows = []
    for msg in (100e3, 100e6):
        for n in sorted(sizes):
            tm, rd = allreduce_once(n, msg)
            rows.append({"N": n, "msg_bytes": int(msg),
                         "fib_time": tm, "fib_rounds": rd})
            print(f"[E1] N={n:>3} M={msg:.0e}: {tm:.3e} с ({rd} раундів)")
    save("e1_time_vs_n.csv", rows)


# ---------- Експеримент 2: навчання з відмовою в заданий момент ----------
def exp_scheduled(n=64, steps=14, fail_tick=60):
    t = FibCirculant(n, RULE)
    rows = []
    for ft in (True, False):
        fm = FailureModel(t, node_repair=80, scheduled={fail_tick: [10, 11, 25, 40]})
        net = Network(t, ALPHA, BETA, failures=fm)
        hist = run_training(t, net, steps, n * 4, T_COMP, COMP_TICKS, seed=1, ft=ft)
        for h in hist:
            rows.append({"mode": "з резервом" if ft else "без резерву",
                         "fail_tick": fail_tick, **h})
        m = [h["contrib_frac"] for h in hist]
        f = [h["full_frac"] for h in hist]
        print(f"[E2] {'з резервом' if ft else 'без резерву'}: "
              f"contrib мін {min(m):.3f}, сер {np.mean(m):.3f}, full мін {min(f):.3f}")
    save("e2_scheduled_failure.csv", rows)


# ---------- Експеримент 3: різна інтенсивність випадкових відмов ----------
def exp_failure_sweep(n=64, steps=12, runs=20):
    t = FibCirculant(n, RULE)
    keys = ("ar_time", "ar_rounds", "contrib_frac", "blocks_lost", "full_frac", "efficiency")
    rows = []
    for p in (0.0, 0.001, 0.005, 0.02):              # частка відмов за 10 тактів
        for ft in (True, False):
            acc = {k: [] for k in keys}
            for seed in range(runs):
                fm = FailureModel(t, node_p=per_tick(p, 10), edge_p=per_tick(p, 10),
                                  node_repair=40, edge_repair=5, random_repair=True, seed=seed)
                net = Network(t, ALPHA, BETA, failures=fm)
                for h in run_training(t, net, steps, n * 4, T_COMP, COMP_TICKS, seed=seed, ft=ft):
                    for k in keys:
                        acc[k].append(h[k])
            row = {"p_per_10_ticks": p, "mode": "з резервом" if ft else "без резерву"}
            for k in keys:
                row[k + "_mean"], row[k + "_std"] = np.mean(acc[k]), np.std(acc[k])
            rows.append(row)
            print(f"[E3] p={p:<6} {row['mode']:<12} contrib {row['contrib_frac_mean']:.3f}"
                  f"  full {row['full_frac_mean']:.3f}  eff {row['efficiency_mean']:.3f}")
    save("e3_failure_sweep.csv", rows)


if __name__ == "__main__":
    exp_broadcast()
    exp_time_vs_n()
    exp_scheduled()
    exp_failure_sweep()
    print(f"\nГотово.")