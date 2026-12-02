"""Physical layouts: qubit positions and the physical connectivity graph.

The physical graph G_phys is fixed by the layout. It is kept separate from
any noise-correlation graph estimated later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np

from qnge.config import Topology


@dataclass(frozen=True)
class Layout:
    positions: np.ndarray  # (n, 2)
    graph: nx.Graph  # physical connectivity, nodes 0..n-1

    @property
    def n(self) -> int:
        return self.positions.shape[0]

    def distances(self) -> np.ndarray:
        """Euclidean distance matrix between qubit positions."""
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        return np.sqrt((diff**2).sum(-1))


def build_layout(topo: Topology, rng: np.random.Generator | None = None) -> Layout:
    n, s = topo.n, topo.spacing
    if n < 2:
        raise ValueError("need at least 2 qubits")
    if s <= 0:
        raise ValueError("spacing must be positive")

    if topo.kind == "chain":
        pos = np.column_stack([np.arange(n) * s, np.zeros(n)])
        g = nx.path_graph(n)
    elif topo.kind == "ring":
        if n < 3:
            raise ValueError("a ring needs at least 3 qubits")
        radius = s / (2.0 * math.sin(math.pi / n))  # neighbour chord = spacing
        ang = 2.0 * math.pi * np.arange(n) / n
        pos = np.column_stack([radius * np.cos(ang), radius * np.sin(ang)])
        g = nx.cycle_graph(n)
    elif topo.kind == "lattice":
        side = math.isqrt(n)
        if side * side != n:
            raise ValueError(f"lattice needs a perfect-square n, got {n}")
        idx = np.arange(n)
        pos = np.column_stack([(idx % side) * s, (idx // side) * s]).astype(float)
        g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(side, side), ordering="sorted")
    elif topo.kind == "random":
        if rng is None:
            raise ValueError("random topology needs a generator")
        if not 0 < topo.p_edge <= 1:
            raise ValueError("p_edge must be in (0, 1]")
        g = nx.gnp_random_graph(n, topo.p_edge, seed=int(rng.integers(2**32)))
        # Positions only matter for plotting here; the default kernel for a
        # random graph is the diffusion kernel, which uses the graph itself.
        pos = rng.uniform(0.0, math.sqrt(n) * s, size=(n, 2))
    else:
        raise ValueError(f"unknown topology kind: {topo.kind}")

    return Layout(positions=np.asarray(pos, dtype=float), graph=g)
