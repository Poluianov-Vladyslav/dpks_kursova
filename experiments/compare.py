import csv, os
import math
from pathlib import Path
from fibnet.fib import torus, hypercube, measure
from fibnet.sim.topology import FibCirculant
from fibnet.routing.routing_alltoall import allgather_plan

ROOT = Path(__file__).resolve().parent.parent
OUT = str(ROOT / "results" / "ch3")
os.makedirs(OUT, exist_ok=True)
ALPHA, BETA = 5e-6, 8e-11
SIZES = (16, 32, 64, 128, 256, 512)
MSGS = (100e3, 100e6)

def bound(D, S, n, M):
    return 2 * (D * ALPHA + (n - 1) / S * (M / n) * BETA)

def ring(n, M):
    rounds = math.ceil((n - 1) / 2)
    return 2 * (rounds * ALPHA + rounds * (M / n) * BETA)

def fib_time(n, M):
    dmax, per_round = allgather_plan(FibCirculant(n, "Ф3"))
    sum_l = sum(max(c.values()) for c in per_round if c)
    return 2 * (dmax * ALPHA + sum_l * (M / n) * BETA)

rows = []
for M in MSGS:
    for n in SIZES:
        tor, hc = measure(torus(n), n), measure(hypercube(n), n)
        rows.append({"msg_bytes": int(M), "N": n,
                     "ring": ring(n, M),
                     "torus": bound(tor["diameter"], tor["degree"], n, M),
                     "hypercube": bound(hc["diameter"], hc["degree"], n, M),
                     "fib": fib_time(n, M)})
        r = rows[-1]
        print(f"M={M:.0e} N={n:>3}: кільце {r['ring']:.3e}  тор {r['torus']:.3e}  "
              f"гіперкуб {r['hypercube']:.3e}  Ф3 {r['fib']:.3e}")

with open(os.path.join(OUT, "compare.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)