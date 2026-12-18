"""Study 13's two single-sweep methods, given as (start, end) on the shelf floor, run from the current state:
random (`heuristic_sweep.random_points`, a refused stroke drawn again, up to MAX_SWEEP_ATTEMPTS) and heuristic
(`heuristic_sweep.heuristic_candidates`, best first, a refused one giving way to the next). One sweep through
skills/sweep.sweep_between, classified by rule v2, then one grasp + pull unless it failed. Studies 13 and 14.

    rng = method_rng(study_seed, n_cylinders, scene_index, "heuristic")
    with retrieval_check.simulation_copy(env):
        row = run_method(env, "heuristic", corridor, blocker_names, rng)
"""

from __future__ import annotations

import common  # noqa: F401  sets sys.path and MUJOCO_GL before mujoco loads
import numpy as np

from common import heuristic_sweep, imm4m, ngr, random_sweeps, retrieval_check
from common.shelf_env import RunLog
from skills import sweep as sweep_skill
from so101sim.shelf import TARGET, TOPPLE_DEG

METHODS = ("random", "heuristic")
MAX_SWEEP_ATTEMPTS = 200  # random: strokes drawn before giving up on a scene
NO_EXECUTABLE_SWEEP = "no executable sweep"
METHOD_SEED_TAG = 2  # the methods' seeds: [study_seed, METHOD_SEED_TAG, N, scene, method index]


def method_rng(study_seed: int, n_cylinders: int, scene_index: int, method: str) -> np.random.Generator:
    return np.random.default_rng([study_seed, METHOD_SEED_TAG, n_cylinders, scene_index, METHODS.index(method)])


def first_executed(env, method: str, corridor: ngr.Corridor, names: list[str], rng: np.random.Generator):
    """Plan and run this method's sweep, taking the next stroke while one is refused. Returns (stroke info, plan,
    env info) or (stroke info, None, None) if none ran."""
    floor = heuristic_sweep.reachable_floor(env.env.layout)
    if method == "heuristic":
        candidates = heuristic_sweep.heuristic_candidates(env, corridor, names, rng)
        strokes = ((c.start_xy, c.end_xy, {"aimed_at": " ".join(c.cylinders), "side": c.side,
                                            "predicted_overlap_left_mm": round(c.overlap_left_m * 1000, 1)})
                   for c in candidates)
        meta = {"candidates": len(candidates)}
    else:
        strokes = ((*random_points[:2], {"rejected_draws": random_points[2]})
                   for random_points in (heuristic_sweep.random_points(rng, floor) for _ in range(MAX_SWEEP_ATTEMPTS)))
        meta = {}
    refusals = 0
    for start, end, about in strokes:
        plan = sweep_skill.sweep_between(env, start, end)
        if plan.refused is None:
            info = sweep_skill.execute(env, plan)
            if info["refused"] is None:
                return {**meta, **about, "refusals": refusals}, plan, info
        refusals += 1
    return {**meta, "refusals": refusals}, None, None


def run_method(env, method: str, corridor: ngr.Corridor, names: list[str], rng: np.random.Generator,
               after_failure_s: float = 0.0) -> dict:
    """One sweep by `method` from the current state, then grasp + pull unless the sweep failed. Leaves the env where
    it ended (callers wrap it in retrieval_check.simulation_copy)."""
    env.log = RunLog()
    env.phase = "sweep"
    stroke, plan, info = first_executed(env, method, corridor, names, rng)
    row = {"method": method, **stroke}
    if plan is None:
        return {**row, "outcome": NO_EXECUTABLE_SWEEP}
    log = env.log
    touched = [n for n in (log.arm_gray_touch, TARGET if log.max_contact_force_n > 0 else None) if n]
    row.update({"start_x_m": round(plan.start_xy_m[0], 4), "start_y_m": round(plan.start_xy_m[1], 4),
                "end_x_m": round(plan.end_xy_m[0], 4), "end_y_m": round(plan.end_xy_m[1], 4),
                "direction_deg": round(float(np.degrees(plan.direction_rad)), 2),
                "length_cm": round(plan.length_m * 100, 2), "height_mm": round(plan.height_m * 1000),
                "contact": bool(touched), "touched_first": " ".join(touched),
                "sweep_max_tilt_deg": round(log.max_cylinder_tilt_deg, 1),
                "max_contact_force_n": round(max(log.max_contact_force_n, log.max_gray_contact_force_n), 1),
                "max_any_contact_force_n": round(log.max_any_contact_force_n, 1)})
    failed = random_sweeps.classify_v2(log, info["failure"])
    row["sweep_outcome"] = failed or "ok"
    row["_plan"] = plan
    if failed is not None:
        if after_failure_s:
            env.hold(after_failure_s, f"after the failure ({failed})")
        return {**row, "outcome": failed, "retrieved": False, "toppled": failed == "toppled",
                "max_tilt_deg": round(log.max_cylinder_tilt_deg, 1)}
    env.phase = "pick + pull"
    result = retrieval_check.pick_and_pull(env, env.env.cylinder_pose(TARGET)["pos"][:2].copy())
    toppled = log.max_cylinder_tilt_deg > TOPPLE_DEG or "toppled" in result["reason"]
    if not result["success"] and after_failure_s:
        env.hold(after_failure_s, "after the failed retrieve")
    return {**row, "outcome": "retrieved" if result["success"] else "still blocked", "retrieved": result["success"],
            "retrieve_reason": result["reason"], "toppled": toppled, "max_tilt_deg": round(log.max_cylinder_tilt_deg, 1)}


def checked_heuristic(env, study_seed: int, n_cylinders: int, scene_index: int, corridor: ngr.Corridor,
                      names: list[str], max_simulations: int, rule: str = "strict") -> tuple[imm4m.Result, int]:
    """"heuristic + sim check" (studies 14 and 15): study 13's heuristic candidates for this scene (its seed, so the
    same ranked list), simulated in rank order with imm4m's validity `rule`; the first valid one is the plan. Returns
    the Result and how many candidates there were."""
    rng = method_rng(study_seed, n_cylinders, scene_index, "heuristic")
    candidates = heuristic_sweep.heuristic_candidates(env, corridor, names, rng)
    steps = [imm4m.Step(" ".join(c.cylinders), c.start_xy, c.end_xy, c.end_xy, 1) for c in candidates]
    return imm4m.first_valid(env, steps, max_simulations, rule), len(candidates)
