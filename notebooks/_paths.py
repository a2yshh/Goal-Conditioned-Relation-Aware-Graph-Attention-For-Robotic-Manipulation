"""Resolve notebook inputs and outputs independently of the kernel directory."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _configured_path(name, default):
    value = Path(os.environ.get(name) or default).expanduser()
    return (ROOT / value).resolve()


RAW_DIR = _configured_path("GOALCONDATT_RAW_DIR", ROOT / "data" / "raw")
SCENE_GRAPH_DIR = _configured_path("GOALCONDATT_SCENE_GRAPH_DIR", ROOT / "data" / "scene_graphs")
GRAPH_DIR = _configured_path("GOALCONDATT_GRAPH_DIR", ROOT / "data" / "graph_splits")
OUTPUT_DIR = _configured_path("GOALCONDATT_OUTPUT_DIR", ROOT / "outputs")
CHECKPOINT_FILE = str(_configured_path(
    "GOALCONDATT_CHECKPOINT",
    OUTPUT_DIR / "checkpoints" / "goal_conditioned_graph_transformer.pt",
))
TASK_NAME = os.environ.get("GOALCONDATT_TASK", "turn_on_the_stove")
DEMO_NAME = os.environ.get("GOALCONDATT_DEMO", "demo_0")


def configure_mujoco():
    os.environ.setdefault("MUJOCO_GL", "glfw")


def trajectory_file(filename):
    return str(RAW_DIR / filename)


def graph_file(filename):
    return str(GRAPH_DIR / filename)


def output_dir(*parts):
    folder = OUTPUT_DIR.joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


def output_file(*parts):
    path = OUTPUT_DIR.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)
