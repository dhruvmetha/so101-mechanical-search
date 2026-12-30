"""Single-stroke fallbacks for the SO-101 wide-cylinder shelf, distances in meters."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Stroke:
    cylinder: str
    start_xy: tuple
    end_xy: tuple
    source: str
    fallback: bool = True


def inset(x, y):
    """Clip against the low closed-jaw workspace. The simulator still checks the entire path."""
    x = min(0.440, max(0.302, x))
    # The closed jaws are asymmetric. The 23 mm path probe has less room on the right.
    ymax = 0.139 if x < 0.382 else 0.135
    return x, max(-0.135, min(y, ymax))


def variants(row, pan):
    """Repair near successes, then push the blocker envelope across the target's approach ray."""
    previous = row["methods"]["phis_first"]["attempts"]
    dirty = [
        a
        for a in previous
        if a["stage"]
        in ("pick gray contact", "pull gray contact", "grasp_blocked", "carry_blocked")
    ]
    for a in dirty[:2]:
        x, y = a["start"]
        u, v = a["end"]
        length = math.hypot(u - x, v - y)
        if length:
            end = inset(u + 0.021 * (u - x) / length, v + 0.021 * (v - y) / length)
            yield Stroke(a["target"], (x, y), end, "extend")

    pos = row["positions"]
    rx, ry = pos["cyl_red"]
    names = row["blocker_names"]
    if not names:
        return
    slope = (ry - pan[1]) / (rx - pan[0])

    def ray(x):
        return pan[1] + (x - pan[0]) * slope

    def lateral(group, sign, entry, finish, travel, back=0.052):
        # Use the outermost blocker to locate the closed jaw at entry and the
        # deepest to set penetration. Terminate beyond the measured open-jaw
        # corridor, with allowance for the offset from contact to jaw midpoint.
        depth = max(pos[n][0] for n in group)
        x, u = depth + entry, depth + finish
        edge = min(sign * (pos[n][1] - ray(pos[n][0])) for n in group)
        start = inset(x, ray(x) + sign * (edge - back))
        end = inset(u, ray(u) + sign * travel)
        return Stroke(
            " ".join(group), start, end, "angled" if entry != finish else "lateral"
        )

    sides = [-1, 1] if ry > 0 else [1, -1]
    if abs(ry) < 0.045:
        # Favor the nearer side of the approach corridor on central layouts.
        sides.sort(key=lambda d: -d * sum(pos[n][1] - ray(pos[n][0]) for n in names))
    near_wall = abs(ry) >= 0.075
    if near_wall:
        # Move inward from a shallower start so a wall-side blocker can be
        # contacted by the tip even when a full lateral start will not fit.
        yield lateral(names, sides[0], -0.024, 0.016, 0.067, 0.080)
        yield lateral(names, sides[0], -0.010, 0.005, 0.081, 0.080)

    for d in sides:
        yield lateral(names, d, -0.007, -0.007, 0.077)
    for d in sides:
        yield lateral(names, d, -0.023, 0.020, 0.075, 0.062)

    # Earlier near misses can stem from contacting the target on approach.
    # Run a shallower, longer version to improve jaw clearance at the pick.
    for a in dirty[:2]:
        x, y = a["start"]
        u, v = a["end"]
        yield Stroke(
            a["target"],
            inset(x - 0.014, y),
            inset(u - 0.014, v + math.copysign(0.027, v - y)),
            "shallow",
        )

    if near_wall:
        # A blocker flush against a side may need to be moved along the wall
        # past the grasp, rather than directly across the approach ray.
        name = max(names, key=lambda n: abs(pos[n][1]))
        x, y = pos[name]
        wall_sign = -sides[0]
        if wall_sign * y > 0.085:
            for shift in (0.018, -0.008):
                yield Stroke(
                    name,
                    inset(x - 0.052, y - wall_sign * shift),
                    inset(min(rx + 0.006, 0.424), y - wall_sign * (shift + 0.009)),
                    "along_wall",
                )
        yield lateral([names[0]], sides[0], -0.035, 0.038, 0.084, 0.073)
        yield lateral(names, sides[0], 0.008, -0.009, 0.081, 0.068)
    for d in sides:
        yield lateral(names, d, 0.009, 0.012, 0.076, 0.062)
    for d in sides:
        yield lateral([names[-1]], d, -0.018, 0.006, 0.085, 0.049)
    for d in sides:
        yield lateral([names[0]], d, -0.013, 0.018, 0.072)
    for d in sides:
        yield lateral(names, d, 0.003, -0.026, 0.083, 0.075)


def candidates(row, pan, *, allow_outward=False):
    def key(start, end):
        return tuple(round(v, 5) for v in (*start, *end))

    seen = {key(a["start"], a["end"]) for a in row["methods"]["phis_first"]["attempts"]}
    for step in variants(row, pan):
        x, y = step.start_xy
        u, v = step.end_xy
        k = key(step.start_xy, step.end_xy)
        if (
            k in seen
            or math.hypot(u - x, v - y) < 0.012
            or (
                not allow_outward
                and abs(math.atan2(v - y, u - x)) > math.radians(157.5)
            )
        ):
            continue
        seen.add(k)
        yield step
