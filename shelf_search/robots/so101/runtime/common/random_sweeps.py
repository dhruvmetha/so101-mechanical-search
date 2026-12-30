import numpy as np
from . import scenes
from ..so101sim import shelf_layout
from ..so101sim.shelf import TARGET


def draw_candidate(
    settings, index: int, layout, zone: set | None, seed: list[int] | None = None
) -> scenes.Scene | None:
    """Red uniform over the board where a cylinder fits, accepted only inside the graspable zone (None: anywhere);
    then the grays uniform over the board, 5 mm or more apart. Seeded by `seed`, else (study_seed, index). None if a
    cylinder found no free spot in max_placement_tries draws (the board too crowded)."""
    rng = np.random.default_rng(
        seed if seed is not None else [settings.study_seed, index]
    )
    radius = shelf_layout.CYL_RADIUS
    inset = radius + shelf_layout.WALL_GAP

    def anywhere() -> np.ndarray:
        return np.array(
            [
                rng.uniform(layout.front_x + radius, layout.back_x - inset),
                rng.uniform(-layout.half_width + inset, layout.half_width - inset),
            ]
        )

    positions: dict[str, tuple[float, float]] = {}
    for name in (
        TARGET,
        *(f"{scenes.GRAY_PREFIX}{k}" for k in range(settings.n_grays)),
    ):
        for _ in range(settings.max_placement_tries):
            xy = anywhere()
            if (
                name == TARGET
                and zone is not None
                and not scenes.in_graspable_zone(xy, zone, settings.zone_grid_m)
            ):
                continue
            if all(
                np.linalg.norm(xy - np.asarray(p))
                >= 2 * radius + scenes.MIN_SURFACE_GAP_M
                for p in positions.values()
            ):
                positions[name] = (round(float(xy[0]), 4), round(float(xy[1]), 4))
                break
        else:
            return None
    return scenes.Scene(
        name=f"{settings.scene_prefix}_{index:04d}",
        level="random",
        friction=settings.friction,
        positions=positions,
        description=settings.description,
    )
