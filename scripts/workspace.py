"""Materialize the relative paths expected by the study scripts in an isolated workspace."""

from pathlib import Path
import os, json, shutil

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/runtime.json").read_text())
WORK = (ROOT / os.environ.get("AML_WORK", CONFIG["workspace"])).resolve()


def initialize():
    """Stage code in a new directory and link the read-only study inputs."""
    layout = json.loads((ROOT / "config/stages.json").read_text())
    assert len(set(layout.values())) == len(layout)
    WORK.mkdir(parents=True, exist_ok=False)
    for name, internal in layout.items():
        dest = WORK / internal
        assert dest.resolve().is_relative_to(WORK)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, dest)
    (WORK / "scratch").mkdir()
    (WORK / "data").mkdir()
    (WORK / "data/amlworld").symlink_to(
        (ROOT / os.environ.get("AML_DATA", CONFIG["data"])).resolve(), target_is_directory=True
    )
    print(WORK)


if __name__ == "__main__":
    initialize()
