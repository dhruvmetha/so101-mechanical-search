"""Study 25. All headings, optionally route post-stroke withdrawal and pick."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

from shelf_search.robots.so101.runtime.common import cbs
from shelf_search.robots.so101.runtime.skills import sweep
from shelf_search.robots.so101.runtime import land_samples
from shelf_search.robots.so101.runtime import wall


@contextmanager
def all_headings():
    # The upstream PHIS and Group CBS adapters consult the cone *before*
    # sweep_between, and Group CBS separately restricts its grid motions.
    original = cbs.shelf_problem

    def grid(*args, **kwargs):
        kwargs["forbid_toward_robot"] = False
        return original(*args, **kwargs)

    with (
        patch.object(sweep, "TOWARD_ROBOT_HALF_ANGLE_DEG", 0.0),
        patch.object(land_samples, "MAX_DIRECTION_DEG", 180.0),
        patch.object(cbs, "shelf_problem", grid),
        patch.object(wall, "candidates", partial(wall.candidates, allow_outward=True)),
    ):
        yield
