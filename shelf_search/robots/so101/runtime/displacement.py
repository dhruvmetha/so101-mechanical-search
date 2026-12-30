"""Outcome-blind analytic ordering for a frozen bank of one-stroke sweeps.

The score asks a deliberately modest question.  If a low jaw sweeps through a
gray cylinder, does its *commanded* lateral displacement move that cylinder
away from the red cylinder's straight extraction ray, without driving it into
a side wall or putting the jaw through red?  It is a ranking heuristic only.
It never instantiates MuJoCo, evaluates an outcome, or changes an endpoint.
"""

from __future__ import annotations

from math import hypot

JAW_REACH_M = 0.050
CYL_RADIUS_M = 0.0225  # fixture.setup wide cylinders
# This is the historical 70 mm corridor used by the geometric retrieval
# screen. It includes the cylinder body and open-gripper clearance.
CORRIDOR_HALF_WIDTH_M = 0.070
SIDE_WALL_M = 0.160  # live shelf width 320 mm
PAN_X = 0.0388353
FRONT_X = 0.300


def _segment(point, start, end):
    """Return perpendicular distance, along-track distance and segment length."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = max(hypot(dx, dy), 1e-12)
    along = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length
    fraction = min(1.0, max(0.0, along / length))
    return (
        hypot(point[0] - start[0] - fraction * dx, point[1] - start[1] - fraction * dy),
        along,
        length,
    )


def _normal(red):
    """Unit normal to the red-to-pan extraction axis in shelf coordinates."""
    dx, dy = red[0] - PAN_X, red[1]
    length = max(hypot(dx, dy), 1e-12)
    return -dy / length, dx / length


def _wall_limit(layout):
    if layout is None:
        return SIDE_WALL_M
    if isinstance(layout, dict):
        return float(layout.get("half_width", SIDE_WALL_M))
    return float(getattr(layout, "half_width", SIDE_WALL_M))


def details(positions, blockers, start, end, layout=None):
    """Return auditable analytic terms for one candidate.

    ``positions`` maps cylinder names to XY points.  ``blockers`` names the
    gray cylinders intersecting the initial red extraction corridor.
    """
    start = tuple(map(float, start))
    end = tuple(map(float, end))
    red = tuple(map(float, positions["cyl_red"]))
    nx, ny = _normal(red)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    if length < 1e-9:
        return {
            "score": -1000.0,
            "length": length,
            "contacted": (),
            "reason": "zero_length",
        }

    # A pure straight sweep predicts a point contact displacement parallel to
    # its endpoint vector.  Its magnitude is capped because this is only used
    # as a conservative ordering cue, never as a dynamics substitute.
    ux, uy = dx / length, dy / length
    wall = _wall_limit(layout)
    blocker_set = set(blockers)
    score = -0.15 * length
    contacted = []
    terms = {}

    red_distance, _, _ = _segment(red, start, end)
    # Any direct sweep through red violates the isolated objective.
    red_penalty = max(0.0, 1.0 - red_distance / JAW_REACH_M)
    score -= 4.0 * red_penalty
    terms["red_penalty"] = red_penalty

    for name, point in positions.items():
        if name == "cyl_red":
            continue
        distance, along, span = _segment(point, start, end)
        contact = max(0.0, min(1.0, (JAW_REACH_M - distance) / 0.018))
        # Contact after the endpoint gives no useful physical displacement.
        if along < -0.020 or along > span + 0.020:
            contact *= 0.20
        if not contact:
            continue
        contacted.append(name)
        # The object is reached at the near edge of the jaw-disc chord. Only
        # the portion of the stroke after that event can displace it.
        across = (point[0] - start[0]) * uy - (point[1] - start[1]) * ux
        chord = max(0.0, JAW_REACH_M * JAW_REACH_M - across * across) ** 0.5
        first_contact = min(span, max(0.0, along - chord))
        remaining = max(0.0, span - first_contact)
        predicted = min(remaining, 0.080)
        lateral_before = (point[0] - PAN_X) * nx + point[1] * ny
        # Both possible contact-face signs are unknown.  Choose neither as an
        # oracle.  Credit only the component that increases clearance from the
        # extraction axis in the direction the object already occupies.
        direction = 1.0 if lateral_before >= 0.0 else -1.0
        lateral_delta = direction * predicted * (ux * nx + uy * ny)
        clearance_gain = max(0.0, lateral_delta) / CORRIDOR_HALF_WIDTH_M
        predicted_y = point[1] + predicted * uy
        predicted_x = point[0] + predicted * ux
        wall_cost = (
            max(
                0.0,
                abs(predicted_y) - (wall - CYL_RADIUS_M),
                predicted_x + CYL_RADIUS_M - 0.480,
            )
            / 0.018
        )
        edge_risk = min(
            1.0, max(0.0, FRONT_X + CYL_RADIUS_M - predicted_x) / CYL_RADIUS_M
        )
        score -= 3.0 * contact * edge_risk
        if name in blocker_set:
            # Moving a blocker beyond the corridor is especially useful.
            after_clear = abs(lateral_before + predicted * (ux * nx + uy * ny))
            clears = float(after_clear >= CORRIDOR_HALF_WIDTH_M)
            value = contact * (
                0.55 + min(1.5, clearance_gain) + 0.65 * clears - 1.2 * wall_cost
            )
        else:
            # Collateral gray contact is allowed during the stroke but carries
            # a cost because it can create a new obstruction or a topple. A
            # cylinder that is geometrically driven into the 70 mm corridor
            # receives an additional intrusion penalty using cylinder center offsets.
            before_clear = abs(lateral_before)
            after_clear = abs(lateral_before + predicted * (ux * nx + uy * ny))
            intrusion = max(
                0.0,
                min(1.0, (CORRIDOR_HALF_WIDTH_M - after_clear) / CORRIDOR_HALF_WIDTH_M),
            )
            newly_inward = max(0.0, before_clear - after_clear) / CORRIDOR_HALF_WIDTH_M
            value = -contact * (
                0.30 + 0.55 * wall_cost + 0.50 * intrusion * newly_inward
            )
        score += value
        terms[name] = dict(
            contact=contact,
            remaining=remaining,
            lateral_delta=lateral_delta,
            wall_cost=wall_cost,
            edge_risk=edge_risk,
            value=value,
        )

    # Reward targeting an initial blocker.  A no-contact sweep receives no
    # positive score from this term, and all ties retain original bank order.
    blocker_contacts = sum(name in blocker_set for name in contacted)
    score += 0.15 * blocker_contacts
    # Untouched corridor blockers remain a residual obstruction. This stays a
    # weak term because indirect contacts can move them in real dynamics.
    residual = 0.0
    for name in sorted(blocker_set):
        if name not in positions or name in contacted:
            continue
        point = positions[name]
        lateral = abs((point[0] - PAN_X) * nx + point[1] * ny)
        if lateral < CORRIDOR_HALF_WIDTH_M:
            residual += 1.0 - lateral / CORRIDOR_HALF_WIDTH_M
    score -= 0.35 * residual
    return dict(
        score=score,
        length=length,
        contacted=tuple(contacted),
        blocker_contacts=blocker_contacts,
        residual_obstruction=residual,
        terms=terms,
    )


def order(positions, blockers, steps, layout=None):
    """Return stable descending indices for fixed ``Step`` objects or XY pairs."""
    values = []
    for step in steps:
        if hasattr(step, "start_xy"):
            start, end = step.start_xy, step.end_xy
        else:
            start, end = step
        values.append(details(positions, blockers, start, end, layout)["score"])
    return sorted(range(len(values)), key=lambda index: values[index], reverse=True)
