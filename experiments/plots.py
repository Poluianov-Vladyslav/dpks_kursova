import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = str(ROOT / "results" / "ch3")
OUT = os.path.join(SRC, "plots")
os.makedirs(OUT, exist_ok=True)

GREEN, RED, GRAY = "#2e7d32", "#e04a3a", "#555555"
MODE_COLOR = {"з резервом": GREEN, "без резерву": RED}

def read(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if v in ("", "None", None):
                d[k] = None
            else:
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = v
        out.append(d)
    return out

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)
    print("збережено", name)


def series(rows, xkey, ykey):
    pts = sorted((r[xkey], r[ykey]) for r in rows if r[ykey] is not None)
    return [p[0] for p in pts], [p[1] for p in pts]

def plot_e0():
    rows = read("e0_broadcast.csv")
    n = [int(r["N"]) for r in rows]
    rd = [int(r["rounds"]) for r in rows]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar([str(x) for x in n], rd, color=GREEN)
    ax.bar_label(bars)
    ax.set_xlabel("Кількість вузлів N")
    ax.set_ylabel("Кількість раундів розсилки")
    ax.set_title("ONE-TO-ALL: раунди розсилки ваг")
    ax.grid(True, axis="y", alpha=0.3)
    save(fig, "e0_broadcast.png")

def plot_e1():
    rows = read("e1_time_vs_n.csv")
    labels = {100e3: "Повідомлення 100 КБ (режим затримки)",
              100e6: "Повідомлення 100 МБ (режим пропускної здатності)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, msg in zip(axes, labels):
        sub = [r for r in rows if r["msg_bytes"] == msg]
        x, t = series(sub, "N", "fib_time")
        _, rd = series(sub, "N", "fib_rounds")
        ns = [int(v) for v in x]
        ax.plot(ns, [v * 1e6 for v in t], marker="o", color=GREEN,
                label="Час all-reduce (ліва вісь)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels(ns, rotation=45)
        ax.minorticks_off()
        ax.set_xlabel("Кількість вузлів N")
        ax.set_ylabel("Час all-reduce, мкс")
        ax.set_title(labels[msg], fontsize=10)
        ax.grid(True, alpha=0.3, which="both")

        ax2 = ax.twinx()
        ax2.plot(ns, rd, marker="s", ls="--", color=GRAY, label="Кількість раундів (права вісь)")
        ax2.set_ylabel("Кількість раундів")
        ax2.set_ylim(0, max(rd) + 2)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    fig.suptitle("All-reduce на циркулянті Ф3 без відмов (симуляція)")
    save(fig, "e1_time_vs_n.png")

def plot_e2():
    rows = read("e2_scheduled_failure.csv")
    panels = [("contrib_frac", "Частка врахованих внесків"),
              ("efficiency", "Ефективність кроку t_comp / t_кроку")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, (key, lab) in zip(axes, panels):
        for mode, col in MODE_COLOR.items():
            sub = [r for r in rows if r["mode"] == mode]
            x, y = series(sub, "tick", key)
            ax.plot(x, y, color=col, lw=1.8, marker="o", ms=3, label=mode)
        ax.set_xlabel("Модельний час (такти симуляції)")
        ax.set_ylabel(lab)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("Навчання при відмові кількох вузлів у заданий момент")
    save(fig, "e2_scheduled_failure.png")

def plot_e3():
    rows = read("e3_failure_sweep.csv")
    ps = sorted({r["p_per_10_ticks"] for r in rows})
    x = np.arange(len(ps))
    w = 0.38
    panels = [("contrib_frac", "Частка врахованих внесків"),
              ("efficiency", "Ефективність кроку"),
              ("full_frac", "Частка вузлів з повним результатом")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (key, lab) in zip(axes, panels):
        for i, (mode, col) in enumerate(MODE_COLOR.items()):
            sub = {r["p_per_10_ticks"]: r for r in rows if r["mode"] == mode}
            m = [sub[p][key + "_mean"] for p in ps]
            s = [sub[p][key + "_std"] for p in ps]
            ax.bar(x + (i - 0.5) * w, m, w, yerr=s, capsize=3, color=col, label=mode)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{p:.1%}" for p in ps])
        ax.set_xlabel("Імовірність відмови за 10 тактів")
        ax.set_ylabel(lab)
        ax.grid(True, axis="y", alpha=0.3)
        if key != "blocks_lost":
            ax.set_ylim({"contrib_frac": 0.5, "efficiency": 0.6, "full_frac": 0.0}[key], 1.03)
        ax.legend(fontsize=8)
    fig.suptitle("Випадкові відмови: середнє по 20 запусках × 12 кроків, вуса це стандартне відхилення")
    save(fig, "e3_failure_sweep.png")

def plot_compare():
    rows = read("compare.csv")
    titles = {100e3: "Повідомлення 100 КБ",
              100e6: "Повідомлення 100 МБ"}
    series_ = [("ring", "Кільце", "tab:gray", "o"), ("torus", "2D-тор", "tab:blue", "s"),
               ("hypercube", "Гіперкуб", "tab:green", "^"), ("fib", "Ф3", "tab:orange", "D")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, msg in zip(axes, titles):
        sub = [r for r in rows if r["msg_bytes"] == msg]
        ns = [int(r["N"]) for r in sub]
        for key, name, col, mk in series_:
            ax.plot(ns, [r[key] * 1e6 for r in sub], marker=mk, color=col, label=name)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels(ns)
        ax.minorticks_off()
        ax.set_xlabel("Кількість вузлів N")
        ax.set_ylabel("Час all-reduce, мкс")
        ax.set_title(titles[msg], fontsize=10)
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Порівняння часу all-reduce для різних топологій")
    save(fig, "compare.png")

if __name__ == "__main__":
    plot_e0()
    plot_e1()
    plot_e2()
    plot_e3()
    plot_compare()
    print(f"\nГотово.")