import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .parallel import parallel
from .scheme import Grid, sequential


def main(comm):
    grid = Grid()
    methods = ["line", "grid"] if comm.size > 1 else ["serial"]
    warm = Grid(steps=50, end=50*grid.tau, frames=1)
    if not comm.rank:
        with np.load("report/results.npz") as archive:
            reference = archive["u"][::10].copy()
    rows = []
    for trial in range(6):
        config = grid if trial else warm
        for method in (methods if trial % 2 else methods[::-1]):
            comm.Barrier()
            start = MPI.Wtime()
            if method == "serial":
                values, exchange = sequential(config), 0.
            else:
                values, exchange = parallel(comm, config, method)
            duration = MPI.Wtime()-start
            counters = comm.gather((duration, exchange))
            if not comm.rank and trial:
                error = np.max(np.abs(values-reference))
                if not error < 1e-11:
                    raise ArithmeticError((trial, method, error))
                seconds, halo = max(counters)
                rows.append([method, comm.size, trial, seconds, halo, error])
    if not comm.rank:
        with Path(f"report/p{comm.size}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("method p trial seconds exchange_s max_diff".split())
            writer.writerows(rows)
        print(f"p={comm.size}: {len(rows)} runs, max error {max(r[-1] for r in rows)}", flush=True)


if __name__ == "__main__":
    main(MPI.COMM_WORLD)
