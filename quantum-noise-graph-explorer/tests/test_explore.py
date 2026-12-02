import numpy as np

from qnge import explore as ex_mod


def test_every_preset_runs_and_the_null_case_has_no_edges():
    names = ex_mod.presets()
    assert len(names) == 9 and set(names) == set(ex_mod.PRESET_NOTES)
    out = {n: ex_mod.explore(ex_mod.preset_dict(n), ex_mod.default_config()) for n in names}
    assert out["a-independent"].summary["edges"] == 0
    assert out["b-spatial"].edge_auc > 0.95
    assert out["b-spatial"].fit is not None
    assert out["a-independent"].fit is None  # no length scale in independent noise


def test_overrides_are_applied_and_validated():
    base = ex_mod.preset_dict("b-spatial")
    d = ex_mod.apply_overrides(base, seed=3, n_steps=1000, c=0.2, law="ou", phi=0.5, common_strength=0.4)
    assert d["seed"] == 3 and d["n_steps"] == 1000 and d["spatial"]["c"] == 0.2
    assert d["spatial"]["temporal"] == {**base["spatial"]["temporal"], "law": "ou", "phi": 0.5}
    assert d["common"]["strength"] == 0.4
    assert base["spatial"]["c"] != 0.2  # the original is untouched


def test_shortening_the_record_keeps_planted_events_inside_it():
    d = ex_mod.apply_overrides(ex_mod.preset_dict("e-local-burst"), n_steps=1000)
    assert all(t < 1000 for t in d["local"]["burst_times"])
    d = ex_mod.apply_overrides(ex_mod.preset_dict("f-regime-change"), n_steps=1000)
    assert d["anomalies"][0]["change_time"] == 500


def test_edge_table_and_drawing_threshold():
    ex = ex_mod.explore(ex_mod.preset_dict("b-spatial"), ex_mod.default_config())
    rows = ex.edge_table()
    assert len(rows) == ex.result.graph.number_of_edges()
    assert rows[0]["r"] >= rows[-1]["r"]
    thr = ex_mod.drawing_threshold(ex.result.graph, ex.n)
    kept = ex_mod.graph_without_weak(ex.result.graph, thr).number_of_edges()
    assert 0 < kept <= 3 * ex.n
    assert ex_mod.drawing_threshold(ex.result.graph, ex.n, per_node=100) == 0.0


def test_cautions_flag_naive_tests_on_autocorrelated_noise():
    sc = ex_mod.preset_dict("d-slow-drift")
    cfg = {**ex_mod.default_config(), "significance": "fisher"}
    ex = ex_mod.explore(sc, cfg)
    text = " ".join(ex_mod.cautions(sc, ex))
    assert "autocorrelated" in text and "does not show that one causes" in text


def test_rolling_detects_the_planted_change():
    ex = ex_mod.explore(ex_mod.preset_dict("f-regime-change"), ex_mod.default_config())
    roll = ex_mod.explore_rolling(ex.dataset.observed, 500)
    k = int(np.nanargmax(roll.frobenius))
    assert abs(roll.centres[k] - 2000) <= 500
