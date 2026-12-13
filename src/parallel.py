import numpy as np
from mpi4py import MPI

from .scheme import advance, initial


def layout(n, p):
    if n < p:
        raise ValueError("At least one interior point per block is required")
    base, extra = divmod(n, p)
    counts = np.full(p, base, dtype=np.int32)
    counts[:extra] += 1
    return counts, np.cumsum(counts, dtype=np.int32)-counts


def dimensions(p, method):
    if method == "line":
        return (p,)
    if method == "grid":
        return tuple(MPI.Compute_dims(p, 2))
    raise ValueError(method)


class Blocks:
    def __init__(self, comm, cart, grid):
        self.cart = cart
        self.root = comm.bcast(cart.rank if not comm.rank else None)
        self.px = cart.dims[0]
        self.py = cart.size//self.px
        cx, dx = layout(grid.nx-1, self.px)
        cy, dy = layout(grid.ny-1, self.py)
        self.parts = []
        sizes = []
        for rank in range(cart.size):
            coords = cart.Get_coords(rank)
            i, j = coords[0], coords[1] if len(coords) == 2 else 0
            sx = slice(1+dx[i], 1+dx[i]+cx[i])
            sy = slice(1+dy[j], 1+dy[j]+cy[j])
            self.parts.append((sx, sy, (cx[i], cy[j])))
            sizes.append(cx[i]*cy[j])
        self.sizes = np.array(sizes, dtype=np.int32)
        self.offsets = self.sizes.cumsum()-self.sizes
        self.target = None
        if cart.rank == self.root:
            self.buffer = np.empty(sum(sizes))
            self.target = [self.buffer, self.sizes, self.offsets, MPI.DOUBLE]
        sx, sy, shape = self.parts[cart.rank]
        x, y = grid.coordinates()
        self.start = initial(x[sx], y[sy], grid.eps)
        self.left, self.right = cart.Shift(0, 1)
        if self.py > 1:
            self.down, self.up = cart.Shift(1, 1)
            self.send = np.empty(shape[0])
            self.recv = np.empty(shape[0])

    def exchange(self, u):
        self.cart.Sendrecv(u[1, 1:-1], self.left, 1, u[-1, 1:-1], self.right, 1)
        self.cart.Sendrecv(u[-2, 1:-1], self.right, 2, u[0, 1:-1], self.left, 2)
        if self.py > 1:
            self.send[:] = u[1:-1, 1]
            self.cart.Sendrecv(self.send, self.down, 3, self.recv, self.up, 3)
            if self.up != MPI.PROC_NULL:
                u[1:-1, -1] = self.recv
            self.send[:] = u[1:-1, -2]
            self.cart.Sendrecv(self.send, self.up, 4, self.recv, self.down, 4)
            if self.down != MPI.PROC_NULL:
                u[1:-1, 0] = self.recv

    def collect(self, u, result, index):
        self.cart.Gatherv(u[1:-1, 1:-1].copy(), self.target, root=self.root)
        if self.cart.rank == self.root:
            for rank, (sx, sy, shape) in enumerate(self.parts):
                pos = self.offsets[rank]
                block = self.buffer[pos:pos+self.sizes[rank]]
                result[index, sx, sy] = block.reshape(shape)


def parallel(comm, grid, method):
    dims = dimensions(comm.size, method)
    cart = comm.Create_cart(dims, periods=[False]*len(dims), reorder=True)
    try:
        blocks = Blocks(comm, cart, grid)
        old = blocks.start
        new = old.copy()
        result = grid.snapshots() if not comm.rank else None
        stride = grid.steps//grid.frames
        weights = grid.weights
        blocks.collect(old, result, 0)
        elapsed = 0.
        for m in range(1, grid.steps+1):
            start = MPI.Wtime()
            blocks.exchange(old)
            elapsed += MPI.Wtime()-start
            advance(old, new, *weights)
            old, new = new, old
            if not m % stride:
                blocks.collect(old, result, m//stride)
        return result, elapsed
    finally:
        cart.Free()
