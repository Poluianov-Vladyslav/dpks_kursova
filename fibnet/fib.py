import csv
import math
import os
import sys
import numpy as np
from scipy.sparse.csgraph import floyd_warshall
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

SIZES = [16, 32, 64, 128, 256, 512]
ROOT = Path(__file__).resolve().parent.parent
OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "results" / "ch1")

RULES = {
    "Ф1": lambda f: list(f),
    "Ф2": lambda f: [x for i, x in enumerate(f) if i % 3 != 2],
    "Ф3": lambda f: [x for i, x in enumerate(f) if i % 2 == 0],}

DESC = {"Ф1": "усі", "Ф2": "два, пропуск третього", "Ф3": "через одне"}

def fib_list(limit):
    """Числа Фібоначчі 1, 2, 3, 5, ..."""
    f, a, b = [], 1, 2
    while a <= limit:
        f.append(a)
        a, b = b, a + b
    return f

def steps_for(name, n):
    """Набір кроків циркулянта за правилом"""
    return tuple(RULES[name](fib_list(n // 2)))

def circulant(n, steps):
    return lambda i: {(i + sg * s) % n for s in steps for sg in (1, -1)} - {i}

def torus_dims(n):
    a = max(d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0)
    return a, n // a

def torus(n):
    a, b = torus_dims(n)
    def neigh(i):
        r, c = divmod(i, b)
        return {((r + 1) % a) * b + c, ((r - 1) % a) * b + c,
                r * b + (c + 1) % b, r * b + (c - 1) % b} - {i}
    return neigh

def hypercube(n):
    dim = n.bit_length() - 1
    if 1 << dim != n:
        raise ValueError("Гіперкуб існує лише для N = 2^k")
    return lambda i: {i ^ (1 << b) for b in range(dim)}

def adjacency_matrix(neigh, n):
    """Симетрична матриця суміжності за функцією сусідів."""
    a = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in neigh(i):
            a[i, j] = a[j, i] = 1
    return a

def calculate_topological_properties(adjacency_matrix):
    num_processors = adjacency_matrix.shape[0]
    shortest_paths = floyd_warshall(adjacency_matrix, directed=False)
    if np.isinf(shortest_paths).any():
        raise ValueError("Граф незв'язний")
    d = int(np.max(shortest_paths))
    ad = np.sum(shortest_paths) / (num_processors * (num_processors - 1))
    s = int(np.max(np.sum(adjacency_matrix, axis=1)))
    c = int(np.sum(adjacency_matrix) // 2)
    t = (2 * ad) / s
    return num_processors, d, ad, s, c, t

def measure(neigh, n):
    """Метрики топології у вигляді словника."""
    _, d, ad, s, c, t = calculate_topological_properties(
        adjacency_matrix(neigh, n))
    return {"degree": s, "edges": c, "diameter": d, "avg_dist": ad, "traffic": t}

def run():
    rows = []
    for n in SIZES:
        a, b = torus_dims(n)
        rows.append({"N": n, "topology": "2D-тор", "steps": f"{a}x{b}", **measure(torus(n), n)})
        rows.append({"N": n, "topology": "Гіперкуб", "steps": "-", **measure(hypercube(n), n)})
        for name in RULES:
            steps = steps_for(name, n)
            rows.append({"N": n, "topology": f"Фібоначчі {name}",
                         "steps": ",".join(map(str, steps)),
                         **measure(circulant(n, steps), n)})
    return rows

def save_csv(rows, path):
    fields = ["N", "topology", "steps", "degree", "edges", "diameter", "avg_dist", "traffic"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "avg_dist": f"{r['avg_dist']:.3f}", "traffic": f"{r['traffic']:.3f}"})

def print_table(rows):
    """Друкує таблицю характеристик"""
    print(f"{'P':>4}  {'Топологія':<16} {'Кроки':<36} {'S':>3} {'C':>5} {'D':>3} {'aD':>6} {'T':>6}")
    for r in rows:
        print(f"{r['N']:>4}  {r['topology']:<16} {r['steps']:<36} "
              f"{r['degree']:>3} {r['edges']:>5} {r['diameter']:>3} "
              f"{r['avg_dist']:>6.2f} {r['traffic']:>6.2f}")

def to_cell(i, b):
    """Номер вузла i -> клітинка тора з b стовпцями."""
    return divmod(i, b)

def torus_distance(p, q, a, b):
    dr = abs(p[0] - q[0])
    dc = abs(p[1] - q[1])
    return min(dr, a - dr) + min(dc, b - dc)

def embedding_stats(n, steps):
    """Розтягнення ребер циркулянта при відображенні вузол i -> клітинка i тора"""
    a, b = torus_dims(n)
    worst, total, count = 0, 0, 0
    for i in range(n):
        for s in steps:
            j = (i + s) % n
            d = torus_distance(to_cell(i, b), to_cell(j, b), a, b)
            worst = max(worst, d)
            total += d
            count += 1
    return worst, total / count

def run_embedding():
    """Розтягнення ребер для Ф1–Ф3"""
    rows = []
    for n in SIZES:
        a, b = torus_dims(n)
        for name in RULES:
            steps = steps_for(name, n)
            worst, avg = embedding_stats(n, steps)
            rows.append({"N": n, "torus": f"{a}x{b}", "set": name,
                         "max_dilation": worst, "avg_dilation": avg})
    return rows

def save_embedding(rows, path):
    fields = ["N", "torus", "set", "max_dilation", "avg_dilation"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "avg_dilation": f"{r['avg_dilation']:.3f}"})

def print_embedding(rows):
    print("\nВідображення на 2D-тор (розтягнення ребер):")
    print(f"{'N':>4}  {'Тор':<7} {'Набір':<4} {'макс.':>5} {'сер.':>6}")
    for r in rows:
        print(f"{r['N']:>4}  {r['torus']:<7} {r['set']:<4} "
              f"{r['max_dilation']:>5} {r['avg_dilation']:>6.2f}")

STYLE = {
    "2D-тор": ("tab:blue", "s"),
    "Гіперкуб": ("tab:green", "^"),
    "Фібоначчі Ф1": ("tab:red", "D"),
    "Фібоначчі Ф2": ("tab:purple", "D"),
    "Фібоначчі Ф3": ("tab:orange", "D"),
}

def legend_label(name):
    if name == "2D-тор":
        return "2D-тор (S=4)"
    if name == "Гіперкуб":
        return "Гіперкуб (S=log₂N)"
    return f"{name} ({DESC[name.split()[-1]]})"

def plot_metric(rows, key, ylabel, path, logy=False):
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    for name, (color, marker) in STYLE.items():
        pts = [(r["N"], r[key]) for r in rows if r["topology"] == name]
        ax.plot(*zip(*pts), marker=marker, color=color, label=legend_label(name))
    ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels(SIZES)
    ax.set_xlabel("Кількість вузлів N")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def plot_panels(n, path):
    palette = ["#888780", "#1D9E75", "#0F6E86", "#7F77DD", "#BA7517", "#D4537E"]
    pos = [(math.cos(2 * math.pi * i / n + math.pi / 2),
            math.sin(2 * math.pi * i / n + math.pi / 2)) for i in range(n)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    for ax, name in zip(axes, RULES):
        steps = steps_for(name, n)
        for idx, s in enumerate(steps):
            color = palette[idx % len(palette)]
            for i in range(n):
                j = (i + s) % n
                ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                        color=color, lw=1.7 if s == 1 else 1.0, ls="-" if s == 1 else "--", alpha=1 if s == 1 else 0.8, zorder=1)
        for i, (x, y) in enumerate(pos):
            ax.scatter(x, y, s=330, color="white", edgecolor="#2C2C2A", linewidths=1, zorder=3)
            ax.text(x, y, str(i), ha="center", va="center", fontsize=8, zorder=4)
        m = measure(circulant(n, steps), n)
        shown = ", ".join(map(str, steps))
        ax.set_title(f"{name} ({DESC[name]})  {{{shown}}}\n"
                     f"S={m['degree']}, C={m['edges']}, D={m['diameter']}, "
                     f"aD={m['avg_dist']:.2f}", fontsize=10)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(f"Циркулянти з хордами Фібоначчі, N = {n}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)

def main():
    os.makedirs(OUT, exist_ok=True)
    rows = run()
    print_table(rows)
    save_csv(rows, os.path.join(OUT, "metrics_fib.csv"))
    plot_metric(rows, "diameter", "Діаметр D (кількість стрибків)", os.path.join(OUT, "diameter_fib.png"))
    plot_metric(rows, "avg_dist", "Середня відстань aD (кількість стрибків)", os.path.join(OUT, "avg_distance_fib.png"))
    plot_metric(rows, "edges", "Кількість каналів C", os.path.join(OUT, "edges_fib.png"), logy=True)
    plot_metric(rows, "degree", "Ступінь вузла S (портів на вузол)", os.path.join(OUT, "degree_fib.png"))
    plot_panels(16, os.path.join(OUT, "panels_fib_n16.png"))
    emb_rows = run_embedding()
    save_embedding(emb_rows, os.path.join(OUT, "embedding_torus.csv"))
    print_embedding(emb_rows)

if __name__ == "__main__":
    main()
