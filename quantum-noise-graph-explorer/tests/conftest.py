import numpy as np
import pytest

from qnge.config import Topology
from qnge.topology import build_layout


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture(params=["chain", "ring", "lattice", "random"])
def layout(request):
    kind = request.param
    return build_layout(Topology(kind=kind, n=16, p_edge=0.3), np.random.default_rng(7))
