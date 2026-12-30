"""iiwa14 and a constrained Robotiq 3F fingertip branch. SI units, +X into bay."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from math import acos, atan2, cos, hypot, pi, sin
from pathlib import Path

import mujoco as mj
import numpy as np

DATA = Path(__file__).resolve().parent
DT = 0.001
FRONT = 0.91
BOARD = 0.32
OFFSET = 0.119  # link7 origin to palm centre
SPREAD = 0.105
PUSH = 0.855


def vec(a):
    return " ".join(str(float(i)) for i in a)


def rot(i, t):
    m = np.eye(3)
    j, k = (i + 1) % 3, (i + 2) % 3
    m[j, j] = m[k, k] = cos(t)
    m[j, k], m[k, j] = -sin(t), sin(t)
    return m


def quat(m):
    q = np.empty(4)
    mj.mju_mat2Quat(q, m.ravel())
    return vec(q)


@dataclass(frozen=True)
class Scene:
    width: float = 0.40
    depth: float = 0.20
    opening: float = 0.18
    diameter: float = 0.045
    height: float = 0.10
    spread: float = SPREAD
    free: bool = False
    friction: float = 0.4
    density: float = 650
    pad: float = 1.0

    @property
    def r(self):
        return self.diameter / 2


def build(s, xy):
    root = ET.parse(DATA / "arm.xml").getroot()
    root.remove(root.find("keyframe"))
    root.find("compiler").set("meshdir", str(DATA / "assets"))
    root.find("option").attrib.update(
        timestep=str(DT), cone="elliptic", impratio="5", ccd_tolerance="1e-9"
    )
    world = root.find("worldbody")
    act = root.find("actuator")
    eq = ET.SubElement(root, "equality")
    for a, limit in zip(act, [176, 176, 110, 110, 80, 40, 40]):
        a.attrib.update(
            gainprm="5000", biasprm="0 -5000 -115", forcerange=f"-{limit} {limit}"
        )
    for body in world.iter("body"):
        body.set("gravcomp", "1")
        for g in body.findall("geom"):
            if g.get("class") == "collision":
                g.set("rgba", "0 0 0 0")
    for j in world.iter("joint"):
        j.set("armature", ".3")
    for name in ["palm"] + [f"link_{i}" for i in range(4)]:
        ET.SubElement(
            root.find("asset"),
            "mesh",
            name="h" + name,
            file=str(DATA / (name + ".STL")),
        )
    l7 = world.find(".//body[@name='link7']")
    ET.SubElement(
        l7,
        "geom",
        name="adapter",
        type="cylinder",
        size=".04 .01",
        pos="0 0 .055",
        rgba=".25 .26 .28 1",
    )
    palm = ET.SubElement(
        l7,
        "body",
        name="palm",
        pos=vec([0, 0, OFFSET]),
        quat=quat(rot(2, pi / 2) @ rot(0, pi / 2)),
        gravcomp="1",
    )

    def mesh(b, name, i, pos, angle, mass):
        ET.SubElement(
            b,
            "geom",
            name=name,
            type="mesh",
            mesh="h" + i,
            pos=pos,
            euler=f"0 0 {angle}",
            mass=str(mass),
            rgba=".1 .14 .19 1" if i != "link_3" else ".24 .32 .4 1",
            friction=f"{s.pad} .002 .0001",
            condim="4",
            solref=".003 1",
        )

    mesh(palm, "palm", "palm", "0 0 0", 0, 1.35)
    for f, z in zip("ABC", [0, 0.036, -0.036]):
        R = (
            rot(2, pi / 2)
            if f == "A"
            else rot(2, -pi / 2) @ rot(1, pi - np.sign(z) * s.spread)
        )
        base = ET.SubElement(
            palm,
            "body",
            name=f + "0",
            pos=vec([-0.0455 if z else 0.0455, 0.0214, z]),
            quat=quat(R),
            gravcomp="1",
        )
        mesh(base, f + "0", "link_0", ".020 0 0", 0, 0.05)
        prox = ET.SubElement(base, "body", name=f + "1", pos=".020 0 0", gravcomp="1")
        # Middle hinge locked straight in the parallel fingertip regime.
        mesh(prox, f + "1", "link_1", ".050 -.028 0", -0.52, 0.12)
        middle = ET.SubElement(
            prox,
            "body",
            name=f + "2",
            pos=".050 -.028 0",
            euler="0 0 -.52",
            gravcomp="1",
        )
        mesh(middle, f + "2", "link_2", ".039 0 .0075", 0, 0.09)
        tip = ET.SubElement(middle, "body", name=f + "3", pos=".039 0 0", gravcomp="1")
        mesh(tip, f + "3", "link_3", "0 0 0", 0.52, 0.07)
        ET.SubElement(
            tip, "site", name=f, pos=vec(rot(2, 0.52) @ [0.0254, 0.0079375, 0])
        )
        for b, j, limits in [
            (prox, f + "p", ".0495 1.2217"),
            (tip, f + "d", "-1.2217 -.0523"),
        ]:
            ET.SubElement(
                b, "joint", name=j, range=limits, armature=".001", damping=".05"
            )
        ET.SubElement(
            eq,
            "joint",
            joint1=f + "d",
            joint2=f + "p",
            polycoef="0 -1 0 0 0",
            solref=".002 1",
            solimp=".99 .999 .001",
        )
        ET.SubElement(
            act,
            "position",
            name=f,
            joint=f + "p",
            kp="42",
            kv="1",
            forcerange="-1.6 1.6",
        )

    def box(name, x, y, z, a, b, c):
        ET.SubElement(
            world,
            "geom",
            type="box",
            name=name,
            pos=vec([x, y, z]),
            size=vec([a, b, c]),
            rgba=".67 .55 .4 1",
            friction=f"{s.friction} .003 .0001",
            solref=".004 1",
        )

    box("table", 0.55, 0, -0.025, 0.85, 0.55, 0.025)
    x, w, h, d = FRONT + s.depth / 2, s.width / 2, s.opening, s.depth / 2
    if s.free:
        cx, cy = xy[0]
        box("floor", cx, cy, BOARD / 2, 0.8 * s.r, 0.8 * s.r, BOARD / 2)
    else:
        box("floor", x, 0, BOARD - 0.0075, d, w, 0.0075)
    if not s.free:
        box("roof", x, 0, BOARD + h + 0.0075, d, w, 0.0075)
        box("back", x + d + 0.0075, 0, BOARD + h / 2, 0.0075, w, h / 2)
        for sign in [-1, 1]:
            box(
                "side" + str(sign),
                x,
                sign * (w + 0.0075),
                BOARD + h / 2,
                d,
                0.0075,
                h / 2,
            )
    for i, (cx, cy) in enumerate(xy):
        b = ET.SubElement(
            world, "body", name=f"o{i}", pos=vec([cx, cy, BOARD + s.height / 2])
        )
        ET.SubElement(b, "freejoint")
        ET.SubElement(
            b,
            "geom",
            name=f"o{i}",
            type="cylinder",
            size=vec([s.r, s.height / 2]),
            density=str(s.density),
            friction=f"{s.friction} .003 .0001",
            condim="6",
            solref=".004 1",
            rgba=".65 .67 .7 1" if i else ".9 .1 .07 1",
        )
        if s.pad < s.friction:
            for f in "ABC":
                ET.SubElement(
                    root.find("contact"),
                    "pair",
                    geom1=f + "3",
                    geom2=f"o{i}",
                    condim="6",
                    friction=f"{s.pad} {s.pad} .003 .0001 .0001",
                    solref=".0035 1",
                )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def gap(q):
    return 2 * (
        0.0455 - 0.05 * sin(q) + 0.028 * cos(q) - 0.039 * sin(q - 0.52) - 0.0079375
    )


def reach(q):
    return 0.0414 + 0.05 * cos(q) + 0.028 * sin(q) + 0.039 * cos(q - 0.52) + 0.0254


def aperture(diameter):
    return float(
        np.interp(
            diameter,
            [gap(t) for t in np.linspace(0.91, 0.055, 100)],
            np.linspace(0.91, 0.055, 100),
        )
    )


class Refusal(Exception):
    pass


def ik(x, y, z, roll=0):
    """Palm origin, horizontal axis and roll. Elbow-up branch with J3 fixed."""
    a = x - OFFSET - 0.081
    yaw = atan2(y, a)
    r = hypot(a, y)
    dz = z - 0.36
    c = (r * r + dz * dz - 0.42**2 - 0.4**2) / (0.84 * 0.4)
    if abs(c) > 1:
        raise Refusal("reach")
    elbow = acos(c)
    shoulder = atan2(r, dz) - atan2(0.4 * sin(elbow), 0.42 + 0.4 * cos(elbow))
    R = rot(1, -shoulder - elbow) @ rot(2, -yaw) @ rot(1, pi / 2) @ rot(2, roll)
    q = [
        yaw,
        shoulder,
        0,
        -elbow,
        atan2(-R[1, 2], -R[0, 2]),
        -acos(np.clip(R[2, 2], -1, 1)),
        atan2(-R[2, 1], R[2, 0]),
    ]
    if np.any(np.abs(q) > np.deg2rad([170, 120, 170, 120, 170, 120, 175]) - 0.002):
        raise Refusal("joint_limit")
    return q


def place(m, d, u):
    d.qpos[:7] = u[:7]
    d.qpos[7:13] = [u[7], -u[7]] * 3
    d.ctrl[:7] = u[:7]
    d.ctrl[7:] = u[7]
    mj.mj_forward(m, d)
