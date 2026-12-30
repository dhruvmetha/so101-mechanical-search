"""Collision hull measurements, relative to commanded cylinder axis."""

import csv

import mujoco as mj
import numpy as np

from .model import BOARD, FRONT, PUSH, Scene, aperture, build, ik, place, reach
from .motion import names


def vertices(m, d, i):
    k = m.geom_dataid[i]
    a = m.mesh_vertadr[k]
    return (
        m.mesh_vert[a : a + m.mesh_vertnum[k]] @ d.geom_xmat[i].reshape(3, 3).T
        + d.geom_xpos[i]
    )


def cloud(m, d):
    return {
        t: vertices(m, d, i)
        for i, t in enumerate(names(m))
        if t == "palm" or t[0] in "ABC"
    }


def clipped(v, cut):
    """Axis extrema of each convex hull restricted to x >= cut (points in m).

    For each direction, maximize linear support with a single inequality.
    The upper bound min_{t>=0} max_i (v_i + t*(x_i-cut)) is tight by LP duality.
    """
    x = v[:, 0] - cut
    if x.min() >= 0:
        return v

    def support(y):
        if x[y.argmax()] >= 0:
            return y.max()
        a, b = 0.0, 1.0
        while x[(y + b * x).argmax()] < 0:
            b *= 2
        for _ in range(32):
            t = (a + b) / 2
            if x[(y + t * x).argmax()] < 0:
                a = t
            else:
                b = t
        return (y + b * x).max()

    return np.array(
        [
            [cut, -support(-v[:, 1]), -support(-v[:, 2])],
            [v[:, 0].max(), support(v[:, 1]), support(v[:, 2])],
        ]
    )


def bounds(m, s, x, y, h, roll, sweep=False):
    """Union over insertion and sampled closure, clipped at bay lip."""
    d = mj.MjData(m)
    q = aperture(s.diameter)
    tcp = np.array([x, y, BOARD + h])
    px = x - reach(q) if not sweep else x - reach(PUSH) + 0.030
    records = []
    samples = (
        [(PUSH, 0)]
        if sweep
        else [(a, 0) for a in np.linspace(aperture(s.diameter + 0.019), q, 9)]
        + [(q, 0.017)]
    )
    for a, dz in samples:
        place(m, d, ik(px, y, tcp[2] + dz, roll) + [a])
        groups = cloud(m, d)
        for key, points in groups.items():
            records.append((key, points - tcp))
        # Menagerie collision spheres of the two terminal links plus adapter cylinder.
        for i, t in enumerate(names(m)):
            if t in ("link6", "link7", "adapter") and m.geom_contype[i]:
                r = m.geom_size[i, 0]
                extent = np.array([0.01, r, r]) if t == "adapter" else np.full(3, r)
                records.append(
                    ("wrist", d.geom_xpos[i] - tcp + np.array([-extent, extent]))
                )

    def limits(group):
        pts = np.vstack(group)
        return np.r_[pts.min(0), pts.max(0)]

    result = {}
    for label, group in [
        ("wrist", [v for k, v in records if k == "wrist"]),
        ("palm", [v for k, v in records if k == "palm"]),
        ("finger", [v for k, v in records if k[0] in "ABC"]),
        (
            "inside",
            [clipped(v, FRONT - x) for k, v in records if v[:, 0].max() + x >= FRONT],
        ),
    ]:
        lo, left, bottom, hi, right, top = limits(group)
        for key, value in zip(
            ("rear", "left", "below", "front", "right", "above"),
            (lo, left, -bottom, hi, right, top),
        ):
            result[label + "_" + key] = round(float(value) * 1000, 3)
    for k, v in {
        "palm_outside": FRONT - x - result["palm_front"] / 1000,
        "back": FRONT + s.depth - x - result["inside_front"] / 1000,
        "side": min(
            s.width / 2 - y - result["inside_right"] / 1000,
            s.width / 2 + y + result["inside_left"] / 1000,
        ),
        "floor": h - result["inside_below"] / 1000,
        "roof": s.opening - h - result["inside_above"] / 1000,
        "table": BOARD
        + h
        - max(result[t + "_below"] for t in ("wrist", "palm", "finger")) / 1000,
    }.items():
        result[k] = round(1000 * v, 3)
    return result


def tipwidth(m):
    d = mj.MjData(m)
    place(m, d, ik(0.8, 0, BOARD + 0.048) + [PUSH])
    v = np.vstack(list(cloud(m, d).values()))
    return float(np.ptp(v[v[:, 0] >= v[:, 0].max() - 0.01, 1]))


if __name__ == "__main__":
    rows = []
    for spread in [0, 0.105, 0.125]:
        s = Scene(0.32, 0.18, 0.15, spread=spread)
        m = build(s, [(1, 0)])
        for depth in [55, 90, 110, 145]:
            for roll in [-30, -10, 0, 10, 30, 90]:
                for sweep in [False, True]:
                    z = (
                        48
                        if sweep
                        else (44 if depth == 55 else 52 if depth == 90 else 69)
                    )
                    rows.append(
                        dict(
                            spread=spread,
                            depth=depth,
                            z=z,
                            roll=roll,
                            sweep=sweep,
                            tip_width=1000 * tipwidth(m),
                            **bounds(
                                m,
                                s,
                                FRONT + depth / 1000,
                                0,
                                z / 1000,
                                np.deg2rad(roll),
                                sweep,
                            ),
                        )
                    )
    with open("bounds.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
