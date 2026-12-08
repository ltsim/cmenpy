"""Run history (`cm.history`): the `Tracker` that records a run in RAM.

Pass ``history=True`` or a `cm.Tracker` to `solve`, then read the run from
``model.history``. `cm.metrics` declares custom columns and hooks.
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
from cmenpy.history.views import Event, Front, State

__all__ = [
    "SCHEMA",
    "DiversityMetrics",
    "Event",
    "Front",
    "Meta",
    "State",
    "Tracker",
    "metric",
    "metrics",
    "on_improve",
    "on_nfe",
    "on_target",
]
