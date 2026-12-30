"""Two frozen dependency-graph orders for a bank of straight shelf sweeps.

Both functions are geometric screens.  They inspect the initial cylinder
centres and endpoints only.  They neither call MuJoCo nor score a measured
outcome.  The fixture cylinders have radius 22.5 mm, the reachable shelf
floor is x=0.30..0.48 and y=+-0.16 m.

Access dependencies are inspired by retrieval planning (Nam et al.,
arXiv:1907.03956 and Tian et al., doi:10.1109/TRO.2022.3191596).
Directional contacts are inspired by Anders et al., ICRA 2018, Fig. 4.
These are single-stroke adaptations. The first uses radial gripper access
and the second translates discs along the push, ignoring friction, spin,
deflections and force sharing. No obstacle removal or second push is run.
"""

from __future__ import annotations

from math import hypot

RADIUS = 0.0225
CONTACT = 2 * RADIUS
FRONT, BACK, WALL = 0.30, 0.48, 0.16
PAN_X = 0.0388353
CORRIDOR = 0.070


def _path(step):
    if hasattr(step, "start_xy"):
        return tuple(step.start_xy), tuple(step.end_xy)
    start, end = step
    return tuple(start), tuple(end)


def _projection(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    if length < 1e-10:
        return 0.0, float("inf"), length, (0.0, 0.0)
    ux, uy = dx / length, dy / length
    along = (point[0] - start[0]) * ux + (point[1] - start[1]) * uy
    perp = abs((point[0] - start[0]) * uy - (point[1] - start[1]) * ux)
    return along, perp, length, (ux, uy)


def _contacts(positions, start, end):
    """Names in first-contact order, with a conservative jaw/cylinder tube."""
    found = []
    for name, point in positions.items():
        along, perp, length, _ = _projection(point, start, end)
        if length and perp <= CONTACT and -CONTACT <= along <= length + CONTACT:
            chord = max(0.0, CONTACT * CONTACT - perp * perp) ** 0.5
            if along + chord >= 0 and along - chord <= length:
                found.append((max(0.0, along - chord), name))
    return sorted(found)


def _red_normal(red):
    dx, dy = red[0] - PAN_X, red[1]
    norm = max(hypot(dx, dy), 1e-12)
    return -dy / norm, dx / norm


def access_graph(positions, blockers):
    """Parents obstructing nominal straight reach to each object.

    Red uses the fixture arm corridor. Gray approaches use a closed jaw
    capsule from the front edge. Only closer objects can precede a gray.
    """
    graph = {"cyl_red": set(blockers)}
    for name, (x, y) in positions.items():
        if name == "cyl_red":
            continue
        edge = (FRONT, y * (FRONT - PAN_X) / (x - PAN_X))
        graph[name] = {
            n
            for _, n in _contacts(positions, edge, (x, y))
            if n != name and positions[n][0] < x
        }
    return graph


def access_order(positions, blockers, steps):
    """Prioritize unobstructed prerequisites of red, then access gains."""
    parents = access_graph(positions, blockers)
    needed = set(blockers)
    pending = list(blockers)
    while pending:
        parent = pending.pop()
        for n in parents[parent] - needed - {"cyl_red"}:
            needed.add(n)
            pending.append(n)
    nx, ny = _red_normal(positions["cyl_red"])

    def priority(step):
        start, end = _path(step)
        hits = _contacts(positions, start, end)
        if not hits:
            return (-1, 0, 0, 0, 0)
        at, first = hits[0]
        if any(n == "cyl_red" for _, n in hits):
            return (-2, 0, 0, 0, 0)
        unlocked = sum(parents[n] == {first} for n in needed)
        _, _, length, (ux, uy) = _projection(start, start, end)
        x, y = positions[first]
        offset = (x - PAN_X) * nx + y * ny
        gain = abs(offset + (length - at) * (ux * nx + uy * ny)) - abs(offset)
        return (
            int(first in needed),
            -len(parents[first]),
            int(first in blockers),
            unlocked,
            gain,
        )

    return sorted(range(len(steps)), key=lambda j: priority(steps[j]), reverse=True)


def contact_graph(positions, start, end):
    """Directed potential contacts and maximum transmitted travel per disc.

    Each direct jaw contact is a root edge. Positive projection gives a
    topological order. Retain the largest travel if two paths converge.
    """
    _, _, length, (ux, uy) = _projection(start, start, end)
    along = {n: x * ux + y * uy for n, (x, y) in positions.items()}
    edges = {"jaw": {}}
    travel = dict.fromkeys(positions, 0.0)
    for at, n in _contacts(positions, start, end):
        travel[n] = length - at
        edges["jaw"][n] = at
    for n in sorted(positions, key=along.get):
        t = travel[n]
        if t <= 0:
            continue
        x, y = positions[n]
        edges[n] = {}
        for m, (u, v) in positions.items():
            ds = along[m] - along[n]
            lateral = abs((u - x) * uy - (v - y) * ux)
            if ds <= 0 or lateral >= CONTACT:
                continue
            gap = max(0.0, ds - (CONTACT**2 - lateral**2) ** 0.5)
            if t > gap:
                edges[n][m] = gap
                travel[m] = max(travel[m], t - gap)
    return edges, travel


def chain_order(positions, blockers, steps):
    """Prefer jointly clearing the blockers, penalizing new obstructions."""
    red = positions["cyl_red"]
    nx, ny = _red_normal(red)

    def score(step):
        start, end = _path(step)
        edges, travel = contact_graph(positions, start, end)
        if not edges["jaw"]:
            return -99.0
        _, _, _, (ux, uy) = _projection(start, start, end)
        residual = []
        hazard = 0.0
        for n, (x, y) in positions.items():
            if n == "cyl_red":
                continue
            px, py = x + travel[n] * ux, y + travel[n] * uy
            hazard += (
                max(
                    0.0,
                    abs(py) - WALL + RADIUS,
                    FRONT + RADIUS - px,
                    px - BACK + RADIUS,
                )
                / RADIUS
            )
            # Do not charge stationary bystanders outside the measured corridor.
            if n in blockers or travel[n] > 0:
                across = abs((px - PAN_X) * nx + py * ny)
                depth = (px - red[0]) * ny - (py - red[1]) * nx
                residual.append(
                    max(0.0, min(CORRIDOR - across, CONTACT - depth)) / CORRIDOR
                )
        return (
            -sum(residual)
            - max(residual, default=0.0)
            - hazard
            - 5.0 * ("cyl_red" in edges["jaw"])
            - 2.0 * (travel["cyl_red"] > 0)
        )

    return sorted(range(len(steps)), key=lambda j: score(steps[j]), reverse=True)
