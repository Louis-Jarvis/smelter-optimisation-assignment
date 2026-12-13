"""Expose the source version and revision to Material's page templates."""

import subprocess
import sys
from importlib.metadata import version
from os import getenv
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib


def on_config(config):
    """Add the build metadata before MkDocs renders its pages."""
    root = Path(config.config_file_path).parent
    if sys.version_info >= (3, 11):
        with (root / "pyproject.toml").open("rb") as pyproject:
            package_version = tomllib.load(pyproject)["tool"]["poetry"]["version"]
    else:
        # On Python 3.10, Poetry installs the checkout and its metadata.
        package_version = version("smelter_optimisation")

    source = getenv("GITHUB_HEAD_REF")
    if not source and getenv("GITHUB_REF_TYPE") == "branch":
        source = getenv("GITHUB_REF_NAME")
    if not source:
        source = subprocess.check_output(["git", "branch", "--show-current"], cwd=root, text=True).strip()
    if not source:
        source = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()

    config.extra["package_version"] = package_version
    config.extra["source_revision"] = source
