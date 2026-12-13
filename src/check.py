import numpy as np
from mpi4py import MPI

from .parallel import parallel
from .scheme import Grid, sequential


def direct(grid):
    x, y = grid.coordinates()
    hx, hy = 4/grid.nx, 4/grid.ny
    history = np.full((grid.steps+1, len(x), len(y)), 0.33)
    for i in range(1, grid.nx):
        for j in range(1, grid.ny):
            z = (x[i]-0.5)**2+(y[j]-0.5)**2-0.35**2
            history[0, i, j] = 0.5*np.tanh(z/grid.eps)-0.17
    for m in range(grid.steps):
        u = history[m]
        for i in range(1, grid.nx):
            for j in range(1, grid.ny):
                v = u[i, j]
                dx = (u[i+1, j]-u[i-1, j])/(2*hx)
                dy = (u[i, j+1]-u[i, j-1])/(2*hy)
                xx = (u[i+1, j]-2*v+u[i-1, j])/hx**2
                yy = (u[i, j+1]-2*v+u[i, j-1])/hy**2
                history[m+1, i, j] = v+grid.tau*(grid.eps*(xx+yy)+v*(dx+dy)+v**3)
    return history


def check(comm):
    grids = [Grid(37, 26, 20, 0.02, 20), Grid(comm.size+1, 21, 10, 0.01, 10),
             Grid(50, 50, 500, 4., 10)]
    for g in grids:
        if not comm.rank:
            ref = direct(g)[::g.steps//g.frames]
            np.testing.assert_allclose(sequential(g), ref, atol=1e-11, rtol=0)
        for method in ("line", "grid"):
            result, _ = parallel(comm, g, method)
            if not comm.rank:
                np.testing.assert_allclose(result, ref, atol=1e-11, rtol=0)
                assert np.all(result[:, [0, -1], :] == 0.33)
                assert np.all(result[:, :, [0, -1]] == 0.33)
    if not comm.rank:
        print(f"p={comm.size}: checks passed", flush=True)


if __name__ == "__main__":
    check(MPI.COMM_WORLD)
