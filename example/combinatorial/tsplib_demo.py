"""Solve a TSPLIB instance read with tsp-core.

    python example/combinatorial/tsplib_demo.py path/to/kroA100.tsp [seconds]

tsp-core is not on PyPI and does not install the instance files::

    pip install git+https://github.com/ltsim/tsp-core

The ``.tsp`` / ``.atsp`` files are in ``archives/problems/`` of that repository.
"""

import sys

import numpy as np
from local_search import solve_tsp


def load(path):
    """Return the node ids of a TSPLIB file and its distance matrix."""
    try:
        import tsplib95
    except ImportError:
        sys.exit("pip install git+https://github.com/ltsim/tsp-core")

    problem = tsplib95.load(path)
    # Some files number nodes from 0 and others from 1: never assume either.
    nodes = list(problem.get_nodes())
    dist = np.array([[problem.get_weight(a, b) for b in nodes] for a in nodes])

    return nodes, dist


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)

    nodes, dist = load(sys.argv[1])
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    length, tour = solve_tsp(dist, epochs=10**6, seconds=seconds)

    print(f"{len(nodes)} nodes, tour length {length:.0f}")
    print("tour:", [nodes[i] for i in tour])
