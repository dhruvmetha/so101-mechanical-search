import os
from pathlib import Path

# arrakis has no display. EGL renders offscreen on the GPU. Must be set before mujoco is imported.
os.environ.setdefault("MUJOCO_GL", "egl")

_HERE = Path(__file__).resolve().parent
_MODELS = _HERE / "models" if (_HERE / "models").is_dir() else _HERE.parent / "models"

SCENE_PATH = _MODELS / "scene.xml"
SEARCH_SCENE_PATH = _MODELS / "search_scene.xml"
SHELF_SCENE_PATH = _MODELS / "shelf_scene.xml"
