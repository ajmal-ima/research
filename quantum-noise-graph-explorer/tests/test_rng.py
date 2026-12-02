import numpy as np
import pytest

from qnge.rng import stream


def test_same_seed_and_name_reproduce():
    a = stream(42, "spatial").standard_normal(100)
    b = stream(42, "spatial").standard_normal(100)
    assert np.array_equal(a, b)


def test_names_and_seeds_give_different_streams():
    base = stream(42, "spatial").standard_normal(100)
    assert not np.array_equal(base, stream(42, "common").standard_normal(100))
    assert not np.array_equal(base, stream(43, "spatial").standard_normal(100))


def test_streams_do_not_depend_on_each_other():
    # Drawing from one stream must not change what another stream returns.
    before = stream(5, "local").standard_normal(10)
    stream(5, "spatial").standard_normal(10_000)
    after = stream(5, "local").standard_normal(10)
    assert np.array_equal(before, after)


def test_negative_seed_refused():
    with pytest.raises(ValueError):
        stream(-1, "x")
