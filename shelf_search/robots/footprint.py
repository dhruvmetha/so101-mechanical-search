"""Project sampled robot and payload poses to planar obstacle-clearance discs."""

import mujoco
import numpy as np


def footprints(model, positions, rotations, geoms, radius, floor, top, *, buffers=None):
    """Project a block of sampled frames, in frame and geom order.

    Use matrix-vector and dot products even for tiny vectors. Reducing
    squares along an axis instead can round differently from the scalar
    np.linalg.norm and change the sorted set of swept discs.
    """

    def dot(a, b):
        return (a[..., None, :] @ b[..., :, None])[..., 0, 0]

    def norm(a):
        return np.sqrt(dot(a, a))

    rot = rotations.reshape(-1, len(geoms), 3, 3)
    box = model.geom_aabb[geoms]
    if buffers is None:
        center = positions + (rot @ box[:, :3, None])[..., 0]
        extent = dot(abs(rot[:, :, 2]), box[:, 3:])
    else:
        center = buffers.array("centers", positions.shape)
        vertical = buffers.array("vertical", positions.shape)
        extent = buffers.array("extent", positions.shape[:2])
        np.matmul(rot, box[:, :3, None], out=center[..., None])
        np.add(positions, center, out=center)
        np.abs(rot[:, :, 2], out=vertical)
        np.matmul(vertical[..., None, :], box[:, 3:, None], out=extent[..., None, None])
    enabled = (model.geom_contype[geoms] != 0) | (model.geom_conaffinity[geoms] != 0)
    frame, index = np.nonzero(
        enabled & (center[..., 2] - extent <= top) & (center[..., 2] + extent >= floor)
    )
    rotation = rot[frame, index]
    ids = geoms[index]
    size = model.geom_size[ids]
    kind = model.geom_type[ids]
    cylinder = (kind == mujoco.mjtGeom.mjGEOM_CYLINDER) | (
        kind == mujoco.mjtGeom.mjGEOM_CAPSULE
    )
    other = ~(cylinder | (kind == mujoco.mjtGeom.mjGEOM_SPHERE))
    reach = size[:, 0].copy()
    reach[cylinder] += size[cylinder, 1] * norm(rotation[cylinder, :2, 2])
    half = box[index[other], 3:]
    projection = (abs(rotation[other, :2]) @ half[..., None])[..., 0]
    reach[other] = np.minimum(norm(half), norm(projection))
    return np.column_stack((center[frame, index, :2], radius + reach))
