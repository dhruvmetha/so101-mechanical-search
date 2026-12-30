"""Pre-simulation geometric score for a fixed bank of feasible endpoints.

No simulated state, contacts, or outcomes enter this function. Distances are m.
"""

from math import hypot

PAN_X = 0.0388353
FRONT = 0.30


def segments(p, a, b):
    x, y = p
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = max(hypot(dx, dy), 1e-10)
    along = ((x - a[0]) * dx + (y - a[1]) * dy) / length
    u = min(1.0, max(0.0, along / length))
    return hypot(x - a[0] - u * dx, y - a[1] - u * dy), along, length


def score(positions, blockers, start, end):
    rx, ry = positions["cyl_red"]
    length = hypot(rx - PAN_X, ry)
    nx, ny = -ry / length, (rx - PAN_X) / length
    edge = FRONT, start[1] * (FRONT - PAN_X) / (start[0] - PAN_X)
    lateral = (end[0] - start[0]) * nx + (end[1] - start[1]) * ny
    advance = hypot(end[0] - start[0], end[1] - start[1])
    s = -0.5 * advance
    for name, p in positions.items():
        d, t, extent = segments(p, start, end)
        approach = segments(p, edge, start)[0]
        entry = max(0.0, 1 - approach / 0.045)
        if name == "cyl_red":
            s -= 2 * entry + 2 * max(0.0, 1 - d / 0.054)
            continue
        s -= 0.35 * entry
        contact = min(1.0, max(0.0, (0.050 - d) / 0.022))
        if name not in blockers:
            s -= 0.25 * contact
            continue
        offset = (p[0] - PAN_X) * nx + p[1] * ny
        shift = lateral * min(1.0, max(0.0, (extent - t + 0.030) / extent))
        after = offset + shift
        progress = min(
            1.0, (abs(after) - abs(offset)) / max(0.020, 0.070 - abs(offset))
        )
        s += contact * (
            0.4
            + progress
            + 0.5 * (abs(after) > 0.070)
            - 0.8 * (abs(p[1] + shift * ny) > 0.143)
        )
    return s
