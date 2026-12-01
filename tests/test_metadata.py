"""Package metadata: the status fits the version."""

import tomllib
from pathlib import Path

from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]


def test_a_release_from_1_0_on_is_stable():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = Version(project["version"])
    status = [c for c in project["classifiers"] if c.startswith("Development Status ::")]

    assert version.major >= 1 and not version.is_prerelease
    assert status == ["Development Status :: 5 - Production/Stable"]
