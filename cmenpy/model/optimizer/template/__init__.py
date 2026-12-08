"""The class-style model (`TemplateOptimizerModel`) built by ``@cm.template``."""

import typing

from cmenpy.bounds import Bounds, SequenceStructure
from cmenpy.compile import kernels
from cmenpy.context import MainContextManager, RunResult
from cmenpy.decoder import BaseDecoder
from cmenpy.hints import ScalarType
from cmenpy.hints.option import SenseSpec
from cmenpy.history import Tracker
from cmenpy.model.optimizer.base import (
    BaseOptimizer,
    build_context_manager,
    run_monitored,
    split_seed,
    warn_debug,
    warn_tracker,
)
from cmenpy.model.optimizer.template.protocols import ModelProtocol
from cmenpy.monitor import RunCallback
from cmenpy.target import Target
from cmenpy.terminator import BaseTerminator, RunReport
from cmenpy.tracker import EpochHistory


class TemplateOptimizerModel(BaseOptimizer):
    """Model built by ``@cm.template`` from a class.

    The class supplies ``initialize``/``evolve``; compile options
    (``numba``/``parallel``/``fastmath``/``cache``) are set at instantiation
    and propagate to the class's numba kernels. ``prepare=True`` compiles
    them eagerly at construction instead of on first use.

    Args:
        cls_model: The wrapped class implementing ``initialize``/``evolve``.

    Attributes:
        alias: The wrapped class name.
        model_class: The wrapped class.
        compile_options: Resolved compile options of the model.
        tracker: Deprecated; the snapshots of ``debug=True``.
    """

    def __init__(self, cls_model: type[ModelProtocol]) -> None:
        """Initialize the model state around the wrapped class."""
        self.__alias = str(cls_model.__name__)
        self.__cls_model: type[ModelProtocol] = cls_model
        self.__model: ModelProtocol | None = None
        self.__resource: MainContextManager | None = None
        self.__seed: int | None = None

    @property
    def alias(self) -> str:
        """The wrapped class name."""
        return self.__alias

    @property
    def model_class(self) -> type[ModelProtocol]:
        """The class wrapped by `cmenpy.template`."""
        return self.__cls_model

    @property
    def tracker(self) -> list[EpochHistory]:
        """Deprecated: the snapshots of ``debug=True``."""
        warn_tracker()

        if self.__resource is None:
            return []

        return self.__resource.tracker.history

    @property
    def report(self) -> RunReport | None:
        """How the last ``solve`` ended, or ``None`` before the first run."""
        if self.__resource is None:
            return None

        return self.__resource.report

    @property
    def history(self) -> Tracker | None:
        """The `Tracker` of the last ``solve``, or ``None`` without ``history=``."""
        if self.__resource is None:
            return None

        return self.__resource.history

    @property
    def compile_options(self) -> dict[str, bool]:
        """Compile options (``numba``/``parallel``/``fastmath``/``cache``)."""
        return dict(getattr(self.__model, "_compile_options", {}))

    def prepare(self) -> dict[str, list[str]]:
        """Return the numba kernels declared on the wrapped class.

        Kernels compile on first use; this hook forces compilation with the
        model's compile options and reports their signatures. Kernels running
        uncompiled (``numba=False`` or numba not installed) report the
        ``"<python>"`` marker. Pass ``prepare=True`` at construction to run
        this automatically during instantiation.
        """
        return kernels(self.__cls_model, self.compile_options)

    def solve(
        self,
        f: Target,
        bounds: Bounds | SequenceStructure[ScalarType] | None = None,
        epochs: int | None = None,
        pop_size: int | None = None,
        pop_range: tuple[int, int] | None = None,
        debug: bool = False,
        sense: SenseSpec = "min",
        prepare: bool = False,
        *,
        space: BaseDecoder | None = None,
        terminator: BaseTerminator | None = None,
        callback: RunCallback | None = None,
        history: Tracker | bool | None = False,
    ) -> RunResult:
        """Run the optimization and return the best ``(fitness, solution)``.

        Calls ``initialize`` once, then ``evolve`` per epoch.

        Args:
            f: The objective callable.
            bounds: The search space (or bounds sequence).
            epochs: Total number of epochs.
            pop_size: Population size.
            pop_range: ``(min, max)`` allowed population sizes.
            debug: Deprecated; fills `model.tracker`.
            sense: ``"min"`` (default) or ``"max"``. A sequence with one of them
                per objective makes the run multiobjective.
            prepare: Force compilation of the class's kernels before running.
            space: Decoder of a combinatorial space, instead of ``bounds``.
            terminator: Stops the run early, e.g. ``cm.MaxEvaluation(nfe=...)``.
                A budget in it caps the evaluations exactly.
            callback: Called with each `EpochRecord`; a truthy return stops
                the run.
            history: A `cm.Tracker` that records the run, or ``True`` for a
                new one; read it from `model.history`. Default ``False``,
                which records nothing.

        Returns:
            A `RunResult`: the best fitness and the best solution found, or in a
            multiobjective run the Pareto front (decoded when ``space`` is
            given).

        Raises:
            NotImplementedError: If the model was not instantiated first.
        """
        if self.__model is None:
            raise NotImplementedError()

        if debug:
            warn_debug()

        if prepare:
            self.prepare()

        resource = build_context_manager(
            f,
            bounds,
            epochs,
            pop_size,
            pop_range,
            self.__seed,
            debug,
            sense,
            space,
            terminator,
            callback,
            alias=self.__alias,
            history=history,
            arguments=lambda: getattr(self.__model, "_bound_arguments", {}),
            compile_options=self.compile_options,
        )
        self.__resource = resource
        model = self.__model

        def body() -> None:
            if hasattr(model, "initialize"):
                model.initialize(ctx=resource.context())

            for e in resource.epoch_it:
                model.evolve(e=e, ctx=resource.context())

        return run_monitored(resource, body)

    def __call__(
        self, *args: typing.Any, seed: int | None = None, **kwargs: typing.Any
    ) -> "TemplateOptimizerModel":
        """Return a new model bound to these field values and seed.

        This model is left unchanged, so several configurations can coexist.
        A positional seed is deprecated; positional values after it are field
        values for the wrapped class.

        Args:
            *args: Deprecated leading seed, then positional field values.
            seed: Random seed forwarded to the run.
            **kwargs: Named field values (plus compile options and
                ``prepare``) for the wrapped class.

        Returns:
            A new `TemplateOptimizerModel` wrapping a freshly built instance.

        Raises:
            TypeError: If the seed is given both positionally and as a keyword.
        """
        seed, fields = split_seed(args, seed)

        bound = TemplateOptimizerModel(self.__cls_model)
        bound.__seed = seed
        bound.__model = self.__cls_model(*fields, **kwargs)

        return bound
