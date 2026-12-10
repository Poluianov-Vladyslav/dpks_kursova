import csv
import os
import random
from collections import Counter, deque
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import floyd_warshall

from fibnet.sim.topology import FibCirculant
from fibnet.routing.routing import route
from fibnet.routing.routing_broadcast import broadcast
from fibnet.routing.routing_alltoall import (allgather_tree, allgather_plan, allgather_time,
                                             allgather_exec)

ROOT = Path(__file__).resolve().parent.parent
OUT = str(ROOT / "results" / "ch2")
SIZES = [16, 32, 64, 128, 256, 512]
FAIL_SIZES = [16, 64, 256]
FRACS = (0.01, 0.05, 0.10, 0.30)
CONFIGS = 20
PAIRS = 100

def edge(a, b):
    return (a, b) if a < b else (b, a)

def scenario(t, frac, cfg):
    rng = random.Random(cfg * 1000 + t.n)
    edges = sorted(t.edges())
    de = frozenset(rng.sample(edges, max(1, int(frac * len(edges)))))
    dn = frozenset(rng.sample(range(1, t.n), max(1, int(frac * t.n))))
    return de, dn, rng

def component(t, s, de, dn):
    if s in dn:
        return set()
    seen, q = {s}, deque([s])
    while q:
        a = q.popleft()
        for b in t.neighbors(a):
            if b not in seen and b not in dn and edge(a, b) not in de:
                seen.add(b)
                q.append(b)
    return seen

def unreachable_pairs(t, de, dn):
    alive = [v for v in range(t.n) if v not in dn]
    seen, sizes = set(), []
    for s in alive:
        if s not in seen:
            c = component(t, s, de, dn)
            seen |= c
            sizes.append(len(c))
    return len(alive) * (len(alive) - 1) - sum(k * (k - 1) for k in sizes)

def valid_path(t, p, src, dst, de=frozenset(), dn=frozenset()):
    return (p[0] == src and p[-1] == dst and len(set(p)) == len(p)
            and all(b in t.neighbors(a) and edge(a, b) not in de and b not in dn
                    for a, b in zip(p, p[1:])))

def adjacency(t):
    a = np.zeros((t.n, t.n))
    for i in range(t.n):
        for j in t.neighbors(i):
            a[i, j] = 1
    return a

def part_a():
    rows = []
    print("A. Без відмов (Ф3)")
    for n in SIZES:
        t = FibCirculant(n, "Ф3")
        dist = floyd_warshall(adjacency(t), directed=False)   # лише еталон у тесті
        D = int(dist.max())
        S = len(t.signed_steps())

        # --- ONE-TO-ONE ---
        lens, opt = [], []
        for dst in range(1, n):
            r = route(t, 0, dst)
            assert valid_path(t, r.path, 0, dst), f"некоректний шлях 0->{dst}"
            assert r.failed == 0 and r.hops == len(r.path) - 1
            lens.append(len(r.path) - 1)
            opt.append(dist[0, dst])
        lens, opt = np.array(lens), np.array(opt)
        assert lens.max() <= D, f"N={n}: шлях довший за діаметр"
        sh = n // 3                                            # симетрія
        for dst in range(1, n):
            assert len(route(t, sh, (sh + dst) % n).path) == lens[dst - 1] + 1
        assert route(t, 5, 5).path == [5]

        # --- ONE-TO-ALL ---
        rounds, _ = broadcast(t, 0)
        have = {0}
        for x in rounds:
            assert all(u in have and v in t.neighbors(u) for u, v in x)
            have |= {v for _, v in x}
        assert len(have) == n
        assert len(rounds) == D, f"N={n}: раундів {len(rounds)} ≠ діаметр {D}"
        r2, _ = broadcast(t, n // 3)
        shifted = [sorted(((u + n // 3) % n, (v + n // 3) % n) for u, v in x) for x in rounds]
        assert shifted == [sorted(x) for x in r2], "порушена симетрія розсилки"

        # --- ALL-TO-ALL ---
        sums = {}
        for balance in (False, True):
            depth, pjump, dmax = allgather_tree(t, balance)
            assert len(depth) == n and set(pjump) == set(range(1, n))
            for d, j in pjump.items():
                p = (d - j) % n
                assert p in t.neighbors(d) and depth[p] == depth[d] - 1
            _, plan = allgather_plan(t, balance)
            have_b = [{u} for u in range(n)]
            total = 0
            for k in range(1, dmax + 1):
                sends, chan = [], Counter()
                for r in range(n):
                    for d, j in pjump.items():
                        if depth[d] == k:
                            u, v = (r + d - j) % n, (r + d) % n
                            assert r in have_b[u], "відправник ще не має блоку"
                            sends.append((r, v))
                            chan[(u, j)] += 1
                assert max(chan.values()) == max(plan[k - 1].values())
                for r, v in sends:
                    have_b[v].add(r)
                total += len(sends)
            assert total == n * (n - 1) and all(len(h) == n for h in have_b)
            ex = allgather_exec(t, balance=balance)
            assert ex["repairs"] == 0 and ex["missing"] == 0 and ex["timeouts"] == 0
            assert sum(ex["L"]) == sum(max(c.values()) for c in plan) and len(ex["L"]) == dmax
            sums[balance] = (dmax, sum(max(c.values()) for c in plan))
        assert sums[False][0] == sums[True][0] and sums[True][1] <= sums[False][1]
        if n == 64:                                            # формула α–β
            _, pr = allgather_plan(t)
            assert abs(allgather_time(pr, 1.0, 0.0, 1) - len(pr)) < 1e-9
            assert abs(allgather_time(pr, 0.0, 1.0, 1) - sum(max(c.values()) for c in pr)) < 1e-9

        ideal = (n - 1) / S
        rows.append({"N": n, "D": D, "S": S,
                     "o2o_avg_len": round(lens.mean(), 3), "o2o_opt_len": round(opt.mean(), 3),
                     "o2o_optimal_frac": round(float(np.mean(lens == opt)), 3),
                     "o2o_max_len": int(lens.max()),
                     "bcast_rounds": len(rounds),
                     "ag_rounds": sums[True][0],
                     "ag_sumL_plain": sums[False][1], "ag_sumL_balanced": sums[True][1],
                     "ag_sumL_ideal": round(ideal, 2),
                     "ag_ratio_balanced": round(sums[True][1] / ideal, 3)})
        print(f"  N={n:>3} D={D} | ONE-TO-ONE сер {lens.mean():.2f} (опт {opt.mean():.2f}, "
              f"оптимальних {np.mean(lens == opt):.0%}) | ONE-TO-ALL раундів {len(rounds)} | "
              f"ALL-TO-ALL {sums[False][1]}→{sums[True][1]} (ідеал {ideal:.1f})")
    return rows

def part_b():
    rows = []
    print("B. З відмовами: ті самі сценарії для трьох алгоритмів")
    for n in FAIL_SIZES:
        t = FibCirculant(n, "Ф3")
        for frac in FRACS:
            agg = {"one_to_one": [], "one_to_all": [], "all_to_all": []}
            for cfg in range(CONFIGS):
                de, dn, rng = scenario(t, frac, cfg)

                # --- ONE-TO-ONE ---
                exp = deliv = back = 0
                lens, tos, extra = [], [], []
                for _ in range(PAIRS):
                    s, d = rng.sample(range(n), 2)
                    if s in dn or d in dn:
                        continue
                    can = d in component(t, s, de, dn)
                    r = route(t, s, d, de, dn)
                    assert (r.path is not None) == can, \
                        f"ONE-TO-ONE N={n} {frac} cfg={cfg}: {s}->{d} досяжність {can}"
                    exp += can
                    if r.path is not None:
                        assert valid_path(t, r.path, s, d, de, dn)
                        deliv += 1
                        lens.append(len(r.path) - 1)
                        tos.append(r.failed)
                        extra.append(r.hops - (len(route(t, s, d).path) - 1))
                        back += r.hops != len(r.path) - 1
                rows.append({"algo": "one_to_one", "N": n, "frac": frac, "cfg": cfg,
                             "expected": exp, "delivered": deliv,
                             "steps": round(float(np.mean(lens)), 3) if lens else 0,
                             "timeouts": round(float(np.mean(tos)), 3) if tos else 0,
                             "extra": round(float(np.mean(extra)), 3) if extra else 0,
                             "backtrack_frac": round(back / max(1, deliv), 3)})
                agg["one_to_one"].append((exp, deliv, rows[-1]["steps"], rows[-1]["timeouts"]))

                # --- ONE-TO-ALL (корінь 0) ---
                want = component(t, 0, de, dn)
                rounds, to = broadcast(t, 0, de, dn)
                got = {0}
                for x in rounds:
                    for u, v in x:
                        assert u in got and v in t.neighbors(u)
                        assert edge(u, v) not in de and v not in dn
                    got |= {v for _, v in x}
                assert got == want, f"ONE-TO-ALL N={n} {frac} cfg={cfg}"
                rows.append({"algo": "one_to_all", "N": n, "frac": frac, "cfg": cfg,
                             "expected": len(want), "delivered": len(got),
                             "steps": len(rounds), "timeouts": to,
                             "extra": "", "backtrack_frac": ""})
                agg["one_to_all"].append((len(want), len(got), len(rounds), to))

                # --- ALL-TO-ALL (allgather) ---
                alive = n - len(dn)
                total = alive * (alive - 1)
                unreach = unreachable_pairs(t, de, dn)
                r = allgather_exec(t, de, dn)
                assert r["missing"] == unreach, f"ALL-TO-ALL N={n} {frac} cfg={cfg}"
                for v, blocks in r["have"].items():
                    assert not (blocks & dn), "доставлено блок мертвого вузла"
                rows.append({"algo": "all_to_all", "N": n, "frac": frac, "cfg": cfg,
                             "expected": total - unreach, "delivered": total - r["missing"],
                             "steps": len(r["L"]), "timeouts": r["timeouts"],
                             "extra": r["repairs"], "backtrack_frac": ""})
                agg["all_to_all"].append((total - unreach, total - r["missing"],
                                          len(r["L"]), r["timeouts"]))
            for algo, a in agg.items():
                ok = all(e == d for e, d, _, _ in a)
                print(f"  N={n:>3} {frac:>4.0%} {algo:<11} доставлено=досяжне: {ok} | "
                      f"сер. кроків {np.mean([x[2] for x in a]):.2f}, "
                      f"таймаутів {np.mean([x[3] for x in a]):.2f}")
    return rows

def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    save("nofail.csv", part_a())
    save("failures.csv", part_b())
    print(f"\nУсі перевірки пройдено.")