from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Grid:
    nx: int = 200
    ny: int = 200
    steps: int = 4000
    end: float = 4.
    frames: int = 8
    eps: float = 10**(-1.5)

    def __post_init__(self):
        if min(self.nx-1, self.ny-1, self.steps, self.frames, self.end, self.eps) <= 0:
            raise ValueError("Invalid grid parameters")
        if self.steps % self.frames:
            raise ValueError("Snapshot interval must be integral")
        if self.eps*self.tau*((self.nx/4)**2+(self.ny/4)**2) > 0.5:
            raise ValueError("Time step exceeds diffusion limit")

    @property
    def tau(self):
        return self.end/self.steps

    @property
    def weights(self):
        return self.tau, self.eps, self.nx/4, self.ny/4

    def coordinates(self):
        return np.linspace(-2, 2, self.nx+1), np.linspace(-2, 2, self.ny+1)

    def snapshots(self):
        return np.full((self.frames+1, self.nx+1, self.ny+1), 0.33)


def initial(x, y, eps):
    u = np.full((len(x)+2, len(y)+2), 0.33)
    radius2 = (x[:, None]-0.5)**2 + (y[None, :]-0.5)**2
    u[1:-1, 1:-1] = 0.5*np.tanh((radius2-0.35**2)/eps)-0.17
    return u


@njit(cache=True)
def advance(old, new, tau, eps, ix, iy):
    for i in range(1, old.shape[0]-1):
        for j in range(1, old.shape[1]-1):
            v = old[i, j]
            l, r = old[i-1, j], old[i+1, j]
            b, t = old[i, j-1], old[i, j+1]
            lap = (r-2*v+l)*ix*ix + (t-2*v+b)*iy*iy
            grad = 0.5*((r-l)*ix+(t-b)*iy)
            new[i, j] = v + tau*(eps*lap + v*grad + v*v*v)


def sequential(grid):
    x, y = grid.coordinates()
    old = initial(x[1:-1], y[1:-1], grid.eps)
    new = old.copy()
    result = grid.snapshots()
    result[0] = old
    weights = grid.weights
    stride = grid.steps//grid.frames
    for m in range(1, grid.steps+1):
        advance(old, new, *weights)
        old, new = new, old
        if not m % stride:
            result[m//stride] = old
    return result


if __name__ == "__main__":
    grid = Grid(frames=80)
    x, y = grid.coordinates()
    u = sequential(grid)
    if not np.isfinite(u).all():
        raise ArithmeticError("Nonfinite solution")
    np.savez_compressed("report/results.npz", x=x, y=y,
                        t=np.linspace(0, grid.end, grid.frames+1), u=u)
    print(u.shape, u.min(), u.max())
