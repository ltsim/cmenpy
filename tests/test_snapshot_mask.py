"""`KernelBuffer.snapshot` keeps the current active rows (issue #42)."""

import numpy as np

import cmenpy as cm
from cmenpy.kernel import KernelBuffer, KernelSize
from cmenpy.target import TargetFunction

BOUNDS = cm.Bounds([(-1, 1)])


def first(x):
    return float(x[0])


def changed_buffer():
    """A population that removed and inserted: rows 1, 2 and 3 of 5 are active."""
    size = KernelSize(3, min_size=1, max_size=5)
    buff = KernelBuffer(size, BOUNDS, TargetFunction(first, BOUNDS), "min")
    pop = cm.PopulationSwarm(buff)
    pop.compute << np.array([[0.1], [0.2], [0.3]])

    pop.remove(1)
    pop.insert(np.array([0.4]))  # row 1 again
    pop.insert(np.array([0.5]))  # row 3
    pop.remove(0)

    assert buff.mask.founds == [False, True, True, True, False]

    return buff


def test_snapshot_copies_the_current_mask() -> None:
    buff = changed_buffer()

    assert buff.snapshot.mask.founds == buff.mask.founds


def test_snapshot_mask_is_independent() -> None:
    buff = changed_buffer()
    snap = buff.snapshot

    snap.mask[0] = True
    snap.mask[1] = False

    assert buff.mask.founds == [False, True, True, True, False]

    buff.mask[4] = True

    assert snap.mask.founds == [True, False, True, True, False]


def test_snapshot_stays_empty() -> None:
    assert np.isnan(changed_buffer().snapshot.raw).all()


def test_trials_are_scored_in_the_active_rows() -> None:
    buff = changed_buffer()
    trial = cm.PopulationSwarm(buff.snapshot)

    trial.compute << np.array([[-0.1], [-0.2], [-0.3]])

    np.testing.assert_array_equal(cm.cast(trial.F), [np.nan, -0.1, -0.2, -0.3, np.nan])


def test_ctx_snapshot_follows_a_shrunk_population() -> None:
    seen = {}

    @cm.declare()
    def shrink(args, epoch, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << np.array([[0.1], [0.2], [0.3]])
        pop.remove(0)
        seen["buffer"] = ctx.buff.mask.founds
        seen["snapshot"] = ctx.buff.snapshot.mask.founds

    shrink(seed=1).solve(first, BOUNDS, 1, 3, (1, 3))

    assert seen["snapshot"] == seen["buffer"]
