from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image

out = Path("report")
colors = ["#253575", "#1688AE", "#8ED8D6", "#F8F5DF", "#FEC375", "#E66339", "#92204B"]
cmap = LinearSegmentedColormap.from_list("heat", colors, N=120)


def main():
    with np.load(out / "results.npz") as file:
        u, times, x, y = (file[key] for key in ("u", "t", "x", "y"))
    minimum = u.min(axis=(1, 2))
    maximum = u.max(axis=(1, 2))
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100, facecolor="#F5F7FA")
    fig.text(0.06, 0.905, "Двумерное уравнение теплопроводности",
             color="#182A43", fontsize=18, weight="bold")
    stamp = fig.text(0.94, 0.905, "", ha="right", fontsize=16, color="#295271")
    ax = fig.add_axes([0.075, 0.125, 0.39, 0.695])
    im = ax.imshow(u[0].T, origin="lower", extent=[x[0], x[-1], y[0], y[-1]],
                   cmap=cmap, vmin=-0.75, vmax=0.75, interpolation="bilinear")
    ax.set_xticks(range(-2, 3))
    ax.set_yticks(range(-2, 3))
    ax.set_xlabel("x")
    ax.set_ylabel("y", rotation=0, labelpad=10)
    cb = fig.add_axes([0.49, 0.125, 0.015, 0.695])
    fig.colorbar(im, cax=cb, ticks=np.arange(-0.75, 0.76, 0.25))
    cb.set_title("u", fontsize=11)
    chart = fig.add_axes([0.64, 0.22, 0.30, 0.40], facecolor="#F5F7FA")
    chart.set(xlim=(0, 4), ylim=(-0.8, 0.8), xlabel="Время t")
    chart.set_xticks(range(5))
    chart.set_yticks([-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75])
    chart.grid(color="#D5DFE6", linewidth=0.8)
    chart.spines[["top", "right"]].set_visible(False)
    curves = []
    labels = []
    for j, (name, color) in enumerate([("Минимум", "#175C9C"), ("Максимум", "#B63632")]):
        xpos = 0.635+0.18*j
        fig.text(xpos, 0.78, name, fontsize=12, color=color)
        labels.append(fig.text(xpos, 0.70, "", fontsize=20, color=color, weight="bold"))
        curves.append(chart.plot([], [], lw=2.5, color=color)[0])
    frames = []
    for i, t in enumerate(times):
        stamp.set_text(f"t = {t:.2f}".replace(".", ","))
        im.set_data(u[i].T)
        for label, curve, data in zip(labels, curves, [minimum, maximum]):
            label.set_text(f"{data[i]:.3f}".replace(".", ","))
            curve.set_data(times[:i+1], data[:i+1])
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        if i in (0, 20, 80):
            image.save(out / f"field{i}.png")
        frames.append(image.quantize(colors=256, dither=Image.Dither.NONE))
    frames[0].save(out / "heat.gif", save_all=True, append_images=frames[1:],
                   loop=0, duration=[650]+[100]*(len(frames)-2)+[1300], optimize=False)
    plt.close(fig)


if __name__ == "__main__":
    main()
