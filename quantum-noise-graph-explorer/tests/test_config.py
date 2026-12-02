import pytest

from qnge.config import AnomalySpec, Scenario, SpatialSpec, TemporalSpec


def test_hash_is_stable_and_seed_sensitive():
    a = Scenario(spatial=SpatialSpec(c=0.5))
    assert a.config_hash == Scenario(spatial=SpatialSpec(c=0.5)).config_hash
    assert a.config_hash != a.with_seed(1).config_hash


def test_from_dict_roundtrip_with_nested_specs():
    sc = Scenario(
        spatial=SpatialSpec(c=0.3, temporal=TemporalSpec("ou", phi=0.7)),
        anomalies=(
            AnomalySpec("hidden_coupling", qubits=(1, 2)),
            AnomalySpec("regime_change", change_time=10, after=SpatialSpec(c=0.9)),
        ),
    )
    assert Scenario.from_dict(sc.to_dict()) == sc


def test_unknown_field_refused():
    with pytest.raises(ValueError, match="Unknown field"):
        Scenario.from_dict({"spatial": {"sigmaa": 1.0}})
