# -*- coding: utf-8 -*-
"""
Tests for the package version string.
"""

import re
from importlib import metadata
from pathlib import Path

import pytest

import otex

PYPROJECT = Path(__file__).resolve().parent.parent / 'pyproject.toml'


def _pyproject_version():
    match = re.search(r'^version\s*=\s*"([^"]+)"',
                      PYPROJECT.read_text(encoding='utf-8'), re.MULTILINE)
    return match.group(1)


def test_version_matches_installed_metadata():
    """``otex.__version__`` comes from the installed metadata, not a hardcoded string."""
    try:
        installed = metadata.version('otex')
    except metadata.PackageNotFoundError:
        pytest.skip('otex is not installed as a distribution')
    assert otex.__version__ == installed


def test_version_falls_back_to_pyproject(monkeypatch):
    """An uninstalled source tree reports the adjacent pyproject version."""
    def not_installed(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, 'version', not_installed)
    assert otex._read_version() == _pyproject_version()
