"""Run history (`cm.history`): the `Tracker` that records a run.

Pass ``history=True`` or a `cm.Tracker` to `solve`, then read the run from
``model.history``. `cm.metrics` declares custom columns and hooks. A tracker
also writes the run out when given an open file (jsonl for text, npz for
binary), `cm.CSV`, `cm.HDF5` or your own `cm.Storage`; `load` reads a file of
any of these formats back.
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
