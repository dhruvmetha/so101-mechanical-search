"""Independent GJK distance check for SO-101 collision shapes.

MuJoCo 3.8.1 can return zero even for disjoint boxes or mesh/cylinder
pairs. Bound the distance between convex shapes by a point in their
Minkowski difference and a supporting plane. Fail closed on uncertainty.
"""

from itertools import combinations

import mujoco
import numpy as np

TOL_M = 1e-9


def _support(m, d, i):
    """Extreme world point along a unit direction."""
    geom = mujoco.mjtGeom
    kind = m.geom_type[i]
    size = m.geom_size[i]
    center = d.geom_xpos[i]
    rotation = d.geom_xmat[i].reshape(3, 3)
    axis = rotation[:, 2]
    if kind == geom.mjGEOM_BOX:
        return lambda n: center + rotation @ (size * np.sign(n @ rotation))
    if kind == geom.mjGEOM_SPHERE:
        return lambda n: center + size[0] * n
    if kind == geom.mjGEOM_CAPSULE:
        return lambda n: center + size[0] * n + size[1] * np.sign(n @ axis) * axis
    if kind == geom.mjGEOM_CYLINDER:

        def cylinder(n):
            axial = n @ axis
            # Work in the cap plane. Normalizing n - axial*axis near a
            # vertical query can amplify roundoff into a false overlap.
            radial = rotation[:, :2].T @ n
            norm = np.linalg.norm(radial)
            if norm > 1e-14:
                radial /= norm
            return (
                center
                + size[1] * np.sign(axial) * axis
                + size[0] * (rotation[:, :2] @ radial)
            )

        return cylinder
    if kind == geom.mjGEOM_MESH:
        mesh = m.geom_dataid[i]
        # MuJoCo convex graph: vertex/face counts, edge offsets, then
        # local vertex IDs. Use the compiled hull including maxhullvert.
        start = m.mesh_graphadr[mesh]
        if start < 0:
            raise ValueError("expected a convex mesh graph")
        graph = m.mesh_graph[start:]
        count = graph[0]
        ids = graph[2 + count : 2 + 2 * count]
        vertices = m.mesh_vert[m.mesh_vertadr[mesh] + ids] @ rotation.T + center
        return lambda n: vertices[np.argmax(vertices @ n)]
    raise ValueError("unsupported SO-101 collision shape")


def _closest(points):
    """Closest point to zero on a simplex, retaining only its active face."""
    best = np.inf
    for size in range(1, len(points) + 1):
        for face in combinations(points, size):
            p = face[0]
            if size > 1:
                edges = np.array(face[1:]) - p
                weights = np.linalg.lstsq(edges.T, -p, rcond=None)[0]
                if weights.min() < 0 or weights.sum() > 1:
                    continue
                p = p + weights @ edges
            if p @ p < best:
                best = p @ p
                result = p, face
    return result


def distance(model, data, i, j, cutoff=np.inf):
    """Bound separation to 1 nm up to cutoff. Return zero if unresolved."""
    a, b = _support(model, data, i), _support(model, data, j)
    point = data.geom_xpos[i] - data.geom_xpos[j]
    face = ()
    for _ in range(64):
        upper = np.linalg.norm(point)
        if upper <= TOL_M:
            return 0.0
        n = point / upper
        vertex = a(-n) - b(n)
        lower = float(n @ vertex)
        if lower >= cutoff:
            return cutoff
        if face and upper - lower <= TOL_M:
            return max(0.0, lower)
        point, face = _closest((*face, vertex))
        if len(face) == 4:  # origin inside tetrahedron
            return 0.0
    return 0.0
