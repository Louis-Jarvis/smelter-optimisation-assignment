"""Expose the source version and revision to Material's page templates."""

import subprocess
import sys
from os import getenv
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def on_config(config):
    """Add the build metadata before MkDocs renders its pages."""
    root = Path(config.config_file_path).parent
    try:
        with (root / "pyproject.toml").open("rb") as pyproject:
            package_version = tomllib.load(pyproject)["tool"]["poetry"]["version"]
    except FileNotFoundError:
        package_version = "unavailable"

    source = getenv("GITHUB_HEAD_REF")
    if not source and getenv("GITHUB_REF_TYPE") == "branch":
        source = getenv("GITHUB_REF_NAME")
    if not source:
        try:
            source = _git_revision(root, "branch", "--show-current") or _git_revision(
                root, "rev-parse", "--short", "HEAD"
            )
        except (OSError, subprocess.CalledProcessError):
            source = "unavailable"

    config.extra["package_version"] = package_version
    config.extra["source_revision"] = source


def _git_revision(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
