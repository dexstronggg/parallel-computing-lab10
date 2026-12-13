import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .parallel import dimensions
from .scheme import Grid

out = Path("report")
sizes = (2, 4, 8, 9, 16)


def tables():
    grid = Grid()
    results = {}
    lines = ["| p | Метод | Время, с | Станд. отклонение, с | Ускорение | Эффективность, % | Обмены, с |",
             "|---:|:---|---:|---:|---:|---:|---:|"]
    traffic = ["| p | Сетка по x и y | 1D, байт за шаг | 2D, байт за шаг | 1D, МБ за расчёт | 2D, МБ за расчёт |",
               "|---:|:---|---:|---:|---:|---:|"]
    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("p method mean_s sd_s speedup efficiency_pct exchange_s max_diff".split())
        for p in (1, *sizes):
            with (out / f"p{p}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            for method in (["serial"] if p == 1 else ["line", "grid"]):
                group = [r for r in rows if r["method"] == method]
                assert sorted(int(r["trial"]) for r in group) == list(range(1, 6))
                times = [float(r["seconds"]) for r in group]
                halo = mean(float(r["exchange_s"]) for r in group)
                err = max(float(r["max_diff"]) for r in group)
                t, dev = mean(times), stdev(times)
                assert 0 <= halo < t and err < 1e-11
                if p == 1:
                    base = t
                speed = base/t
                eff = 100*speed/p
                results[method, p] = t, dev, speed, eff
                writer.writerow([p, method, t, dev, speed, eff, halo, err])
                label = {"serial": "Последовательно", "line": "1D", "grid": "2D"}[method]
                lines.append(f"| {p} | {label} | {t:.4f} | {dev:.4f} | {speed:.3f} | {eff:.2f} | {halo:.4f} |")
            if p > 1:
                px, py = dimensions(p, "grid")
                line = 16*(p-1)*(grid.ny-1)
                mesh = 16*((px-1)*(grid.ny-1)+(py-1)*(grid.nx-1))
                factor = grid.steps/1e6
                traffic.append(f"| {p} | {px} × {py} | {line} | {mesh} | {line*factor:.2f} | {mesh*factor:.2f} |")
    for name, table in [("table", lines), ("traffic", traffic)]:
        (out / f"{name}.md").write_text("\n".join(table)+"\n", encoding="utf-8")
    return results


def plots(results):
    for index, name, label in [(0, "time", "Время, с"), (2, "speedup", "Ускорение, раз"),
                               (3, "efficiency", "Эффективность, %")]:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        if index != 3:
            ax.axhline(results["serial", 1][index], color="#535D75",
                       linestyle="--", label="Последовательная версия")
        for method, color, marker, title in [("line", "#A94212", "o", "Полосы (1D)"),
                                              ("grid", "#00726B", "s", "Блоки (2D)")]:
            y = [results[method, p][index] for p in sizes]
            sd = [results[method, p][1] for p in sizes] if index == 0 else None
            ax.errorbar(sizes, y, yerr=sd, color=color, marker=marker,
                        capsize=4, linewidth=2, label=title)
        ax.set_xticks(sizes)
        ax.set_xlabel("Число процессов MPI")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
                   ncol=3, frameon=False)
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)


def fields():
    with np.load(out / "results.npz") as file:
        x, y, times, u = (file[key] for key in ("x", "y", "t", "u"))
    assert u.shape == (81, 201, 201) and np.isfinite(u).all()
    assert np.all(u[:, [0, -1], :] == 0.33) and np.all(u[:, :, [0, -1]] == 0.33)
    with (out / "extrema.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("t min max x_min y_min symmetry_error".split())
        for t, layer in zip(times, u):
            i, j = np.unravel_index(layer.argmin(), layer.shape)
            writer.writerow([t, layer.min(), layer.max(), x[i], y[j],
                             np.max(np.abs(layer-layer.T))])


if __name__ == "__main__":
    plots(tables())
    fields()
