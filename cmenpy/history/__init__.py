"""Run history (`cm.history`): the `Tracker` that records a run.

Pass ``history=True`` or a `cm.Tracker` to `solve`, then read the run from
``model.history``. `cm.metrics` declares custom columns and hooks. A tracker
given an open file or a `cm.Storage` also writes the run out; `load` reads a
file back.
"""

from cmenpy.history.declare import (
    DiversityMetrics,
    metric,
    metrics,
    on_improve,
    on_nfe,
    on_target,
)
from cmenpy.history.meta import SCHEMA, Meta
from cmenpy.history.recorder import Tracker
from cmenpy.history.storage import CSV, HDF5, Run, Storage, load
from cmenpy.history.views import Event, Front, State

__all__ = [
    "CSV",
    "HDF5",
    "SCHEMA",
    "DiversityMetrics",
    "Event",
    "Front",
    "Meta",
    "Run",
    "State",
    "Storage",
    "Tracker",
    "load",
    "metric",
    "metrics",
    "on_improve",
    "on_nfe",
    "on_target",
]
