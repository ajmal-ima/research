import math

import networkx as nx
import numpy as np
import pytest

from qnge.config import Topology
from qnge.topology import build_layout


def test_chain():
    lay = build_layout(Topology("chain", 10))
    assert lay.graph.number_of_edges() == 9
    assert np.allclose(lay.distances()[0, 1], 1.0)


def test_ring_neighbour_distance_equals_spacing():
    lay = build_layout(Topology("ring", 12, spacing=2.0))
    assert lay.graph.number_of_edges() == 12
    d = lay.distances()
    for i in range(12):
        assert math.isclose(d[i, (i + 1) % 12], 2.0, rel_tol=1e-12)


def test_lattice_edges_match_positions():
    lay = build_layout(Topology("lattice", 16))
    assert lay.graph.number_of_edges() == 2 * 4 * 3
    d = lay.distances()
    for u, v in lay.graph.edges():
        assert math.isclose(d[u, v], 1.0)


def test_lattice_needs_square():
    with pytest.raises(ValueError):
        build_layout(Topology("lattice", 15))


def test_random_is_seeded():
    t = Topology("random", 20, p_edge=0.2)
    a = build_layout(t, np.random.default_rng(1))
    b = build_layout(t, np.random.default_rng(1))
    assert nx.utils.graphs_equal(a.graph, b.graph)
    assert np.array_equal(a.positions, b.positions)


def test_random_needs_rng():
    with pytest.raises(ValueError):
        build_layout(Topology("random", 10))
