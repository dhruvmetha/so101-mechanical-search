"""Side-IK steps using the existing model-local probe and NumPy solve."""

import ctypes as ct
import threading
from functools import lru_cache

import numpy as np

from shelf_search.robots.workspace import Buffers, scratch

from . import _library

_worker = threading.local()
_Buffer = ct.POINTER(ct.c_double)


class _Workspace(ct.Structure):
    _fields_ = [
        ("model", ct.c_void_p),
        ("data", ct.c_void_p),
        ("qpos", ct.c_int * 5),
        ("dof", ct.c_int * 5),
        ("site", ct.c_int),
        ("tips", ct.c_int * 2),
        ("low", ct.c_double * 5),
        ("high", ct.c_double * 5),
        ("q", ct.c_double * 5),
        ("dq", ct.c_double * 5),
        ("target", ct.c_double * 3),
        ("max_step", ct.c_double),
        ("j0", _Buffer),
        ("j1", _Buffer),
        ("jacr", _Buffer),
        ("jacobian", _Buffer),
        ("error", _Buffer),
    ]

    def __init__(self, work):
        super().__init__()
        self.model = work.model._address
        self.data = work.data._address
        self.qpos[:], self.dof[:] = work.qpos, work.dof
        self.site, self.tips[:] = work.site, work.tips
        self.low[:], self.high[:] = work.low, work.high
        # _SideWorkspace owns the probe and these fixed scratch buffers.
        self.j0, self.j1, self.jacr = (
            v.ctypes.data_as(_Buffer) for v in work.jacobians
        )
        self.jacobian = work.J.ctypes.data_as(_Buffer)
        self.error = work.error.ctypes.data_as(_Buffer)


@lru_cache(maxsize=1)
def _native():
    fn = _library().so101_side_v1
    fn.argtypes = [ct.POINTER(_Workspace), ct.c_int, ct.c_int]
    fn.restype = ct.c_int
    return fn


def iterate(work, target, q, max_iters, damping_term, max_step):
    if not hasattr(work, "native"):
        work.native = _Workspace(work)
        work.native_q = np.ctypeslib.as_array(work.native.q)
        work.native_step = np.ctypeslib.as_array(work.native.dq)
        work.native_target = np.ctypeslib.as_array(work.native.target)
    state = work.native
    work.native_target[:], work.native_q[:], state.max_step = target, q, max_step
    jac, error = work.J, work.error
    step = _native()
    for index in range(max_iters):
        status = step(state, index > 0, False)
        if status == 1 or (
            status == 2
            and np.linalg.norm(error[:3]) < 1e-4
            and np.linalg.norm(error[3:]) < 1e-4
        ):
            break
        # Keep NumPy's solve and operation order, including the F-order Jacobian.
        np.matmul(jac, jac.T, out=work.normal)
        np.add(work.normal, damping_term, out=work.normal)
        np.matmul(jac.T, np.linalg.solve(work.normal, error), out=work.native_step)
    else:
        step(state, max_iters > 0, True)
    q[:] = work.native_q
    return q


@lru_cache(maxsize=1)
def _retimer():
    fn = getattr(_library(), "so101_retime_v1", None)
    if fn is not None:
        fn.argtypes = [
            np.ctypeslib.ndpointer(
                np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED")
            ),
            ct.c_int,
            ct.c_double,
            ct.c_void_p,
            ct.c_int,
        ]
        fn.restype = ct.c_int
    return fn


def retime(arms, grips, max_step):
    fn = _retimer()
    if fn is None:
        return None
    if not 0 < len(arms) < 2**31 or np.shape(arms) != (len(arms), 5):
        raise ValueError("Expected a nonempty sequence of five arm joints")
    buffers = scratch(_worker, "trajectory", None, Buffers)
    rows = buffers.array("frames", (len(arms), 6))
    np.degrees(arms, out=rows[:, :5])
    rows[:, 5] = grips
    count = fn(rows, len(rows), max_step, None, 0)
    if count < 1:
        raise ValueError("Invalid trajectory or step size")
    # Plans escape the caller and can remain in the beam across many queries.
    out = np.empty((count, 6), dtype=np.float32)
    if fn(rows, len(rows), max_step, out.ctypes.data, count) != count:
        raise RuntimeError("SO-101 retiming count changed")
    return out
