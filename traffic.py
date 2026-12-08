import numpy as np
from numba import njit, prange
import imageio.v3 as iio
from PIL import Image


@njit
def train_1d(arr1d: np.ndarray[tuple[int], np.dtype[np.int64]], val: int):
    trains = []
    start = 0
    active = arr1d[0] == val
    # trains are (start, end, canmove)
    for i, entry in enumerate(arr1d[1:]):
        if entry == val:
            if not active:
                active = True
                start = i + 1
        else:
            if active:
                trains.append((start, i + 1, arr1d[i + 1] == 0))
            active = False
    if active:  # the last entry is `val`
        # if we need to add to a different train
        if arr1d[0] == val:
            if len(trains):
                assert trains[0][0] == 0
                train0 = trains[0]
                trains[0] = (start, train0[1], train0[2])
            else:
                trains.append((0, arr1d.shape[0], False))
        else:  # if there's no train starting at 0, logic is simple
            trains.append((start, arr1d.shape[0], arr1d[0] == 0))

    return trains


@njit(parallel=True)
def step(
    grid: np.ndarray[tuple[int, int], np.dtype[np.int64]],
    gridnew_mem: np.ndarray[tuple[int, int], np.dtype[np.int64]],
):
    assert grid.shape == gridnew_mem.shape
    Ni, Nj = grid.shape
    assert Ni == Nj

    # s,e,c = start, end, check
    for i in prange(Ni):
        trains = train_1d(grid[i, :], 1)
        for s, e, c in trains:
            if c:
                s = (s + 1) % Ni
                e = (e + 1) % Ni
            if e > s:
                gridnew_mem[i, s:e] = 1
            else:
                gridnew_mem[i, s:] = 1
                gridnew_mem[i, :e] = 1
    for j in prange(Ni):
        trains = train_1d(grid[:, j], -1)
        for s, e, c in trains:
            if c and gridnew_mem[e % Ni, j] == 0:
                s = (s + 1) % Ni
                e = (e + 1) % Ni
            if e > s:
                gridnew_mem[s:e, j] = -1
            else:
                gridnew_mem[s:, j] = -1
                gridnew_mem[:e, j] = -1


@njit
def animate(N0_each, Ngrid, Nsteps):
    grids = np.zeros((Nsteps, Ngrid, Ngrid), dtype=np.float64)
    grid = grids[0]
    for _ in range(N0_each):
        i = np.random.randint(0, Ngrid)
        j = np.random.randint(0, Ngrid)
        while grid[i, j] != 0:
            i = np.random.randint(0, Ngrid)
            j = np.random.randint(0, Ngrid)
        grid[i, j] = 1
        i = np.random.randint(0, Ngrid)
        j = np.random.randint(0, Ngrid)
        while grid[i, j] != 0:
            i = np.random.randint(0, Ngrid)
            j = np.random.randint(0, Ngrid)
        grid[i, j] = -1

    for ti in range(Nsteps - 1):
        step(grids[ti], grids[ti + 1])

    return grids


if __name__ == "__main__":
    print("Computing loop")
    grids = animate(1650, 112, 1500)
    print("Computing frames")
    frames = np.zeros(
        (grids.shape[0], grids.shape[1], grids.shape[2], 3), dtype=np.uint8
    )
    tt, ii, jj = np.where(grids > 0)
    frames[tt, ii, jj] = (255, 0, 0)
    tt, ii, jj = np.where(grids < 0)
    frames[tt, ii, jj] = (0, 0, 255)
    print("Saving gif")
    N = np.sum(grids[0] == 1)
    iio.imwrite(f"traffic1_1.gif", frames[:], duration=1, loop=1)
    iio.imwrite(f"traffic1_fast.gif", frames[::3], duration=1, loop=1)
    iio.imwrite(f"traffic1_faster.gif", frames[::10], duration=1, loop=1)
