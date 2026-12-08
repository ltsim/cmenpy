"""Run history: what `cm.Tracker`'s own tests (``test_tracker.py``) do not cover."""

import time
import warnings

import pytest

import cmenpy as cm

BOUNDS = cm.Bounds([(-100, 100)])


@pytest.mark.parametrize("style", ["declare", "template"])
def test_nothing_is_recorded_or_written_by_default(
    style, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    if style == "declare":

        @cm.declare()
        def idle(args, epoch, ctx):
            for _ in epoch:
                pass

        model = idle()
    else:

        @cm.template
        class Idle:
            def initialize(self, ctx) -> None: ...

            def evolve(self, e, ctx) -> None: ...

        model = Idle()

    assert model.history is None

    model.solve(lambda x: 0.0, BOUNDS, 3, 4)

    assert model.history is None
    assert list(tmp_path.iterdir()) == []


def test_wall_time_replaces_cpu_time() -> None:
    times = []

    @cm.declare()
    def timed(args, epoch, ctx):
        for _ in epoch:
            time.sleep(0.01)

        times.append(epoch.wall_time)

        with pytest.warns(DeprecationWarning, match="wall_time"):
            times.append(epoch.cpu_time)

    # The library itself must not touch a deprecated name.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.filterwarnings("ignore", message="`debug=True`")
        timed().solve(
            lambda x: 0.0,
            BOUNDS,
            3,
            4,
            debug=True,
            history=True,
            callback=lambda record: False,
        )

    assert times[0] == times[1] >= 0.005
