"""Per-owner scratch memory. Never publish views as durable search results."""

from contextlib import contextmanager
from math import prod
from operator import index
from threading import local

import numpy as np


def scratch(owner, name, model, create):
    """Borrow one cached workspace bound to this exact model object."""
    entry = getattr(owner, name, None)
    if entry is None or entry[0] is not model:
        entry = (model, create())
        setattr(owner, name, entry)
    return entry[1]


class Buffers:
    """Grow reusable contiguous buffers by purpose and dtype, never by scene id.

    Returned slices are valid until the next request with the same name.
    Fully overwrite them before use, or request a cleared view.
    """

    def __init__(self):
        self._storage = {}
        self.growths = 0

    def array(self, name, shape, dtype=np.float64, *, clear=False):
        if isinstance(shape, (int, np.integer)):
            shape = (shape,)
        shape = tuple(map(index, shape))
        if any(n < 0 for n in shape):
            raise ValueError("Negative workspace dimension")
        dtype = np.dtype(dtype)
        if dtype.hasobject:
            raise TypeError("Scratch buffers require a numeric dtype")
        count = prod(shape)
        buf = self._storage.get(name)
        if buf is not None and buf.dtype != dtype:
            raise TypeError(f"Changed dtype for buffer {name}")
        if buf is None or buf.size < count:
            capacity = count if buf is None else max(count, 2 * buf.size)
            buf = self._storage[name] = np.empty(capacity, dtype=dtype)
            self.growths += 1
        view = buf[:count].reshape(shape)
        if clear:
            view.fill(0)
        return view

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self._storage.values())


class SlotPool:
    """Sequential, nonaliasing storage for one search epoch.

    Reset only after invalidating all public handles. Budgets are reservation
    hints, never a reason to reject a valid successor.
    """

    def __init__(self, create):
        self.create = create
        self._slots = []
        self.used = 0

    @property
    def capacity(self):
        return len(self._slots)

    def reserve(self, count):
        while self.capacity < count:
            self._slots.append(self.create())

    def reset(self):
        self.used = 0

    def acquire(self):
        if self.used == self.capacity:
            self.reserve(self.used + 1)
        slot = self._slots[self.used]
        self.used += 1
        return slot


class SearchStorage:
    """Private to one planning environment. Replay never borrows its slots."""

    def __init__(self, make_snapshot):
        self.states = SlotPool(make_snapshot)
        self.banks = {size: SlotPool(lambda n=size: [None] * n) for size in (64, 192)}
        self.ranking = Buffers()
        self.active = False

    def begin(self, budget):
        self.reset()
        # Large user budgets should not eagerly instantiate thousands of
        # complete MuJoCo arenas. The standard panel uses 32 calls.
        reserve = min(budget, 32)
        self.states.reserve(reserve)
        for pool in self.banks.values():
            pool.reserve(reserve + 1)
        self.active = True

    def reset(self):
        self.active = False
        self.states.reset()
        for pool in self.banks.values():
            pool.reset()

    def bank(self, size):
        return (
            self.banks[size].acquire()
            if self.active and size in self.banks
            else [None] * size
        )

    def snapshot(self):
        return self.states.acquire() if self.active else self.states.create()



_route_worker = local()


@contextmanager
def route_buffers(model, dimension):
    """Borrow a private probe and ABI outputs. Nested calls need separate slots."""
    import mujoco

    free = scratch(_route_worker, f"route_{dimension}", model, list)
    if free:
        slot = free.pop()
        mujoco.mj_resetData(model, slot[0])
        slot[2].fill(0)
    else:
        slot = (
            mujoco.MjData(model),
            np.empty((4096, dimension), dtype=np.float32),
            np.zeros(6, dtype=np.int32),
        )
    try:
        yield slot
    finally:
        free.append(slot)
