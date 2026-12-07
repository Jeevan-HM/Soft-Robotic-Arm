"""Reproducible simulation-only reference-tracking experiments.

The course-project snapshot is private to this experiment, preserving the
original project and its saved policies. See README.md for provenance.
"""

import sys
from pathlib import Path

_vendor = str(Path(__file__).parent / "vendor")
if _vendor not in sys.path:
    sys.path.insert(0, _vendor)
