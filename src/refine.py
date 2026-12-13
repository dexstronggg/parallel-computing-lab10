import csv
from pathlib import Path

import numpy as np

from .scheme import Grid, sequential


def main():
    out = Path("report")
    with np.load(out / "results.npz") as file:
        main_grid = file["u"][::10].copy()
    previous = sequential(Grid(steps=2000))
    with (out / "refine.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("nx ny steps fine_steps max_difference final_difference".split())
        for steps in (4000, 8000, 16000):
            result = main_grid if steps == 4000 else sequential(Grid(steps=steps))
            delta = np.abs(result-previous)
            assert np.isfinite(delta).all()
            writer.writerow([200, 200, steps//2, steps, delta.max(), delta[-1].max()])
            previous = result


if __name__ == "__main__":
    main()
