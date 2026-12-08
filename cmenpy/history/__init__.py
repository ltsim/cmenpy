"""Run history (`cm.history`): the `Tracker` that records a run in RAM.

Pass ``history=True`` or a `cm.Tracker` to `solve`, then read the run from
``model.history``.
"""

from cmenpy.history.meta import SCHEMA, Meta
from cmenpy.history.recorder import Front, Tracker

__all__ = ["SCHEMA", "Front", "Meta", "Tracker"]
