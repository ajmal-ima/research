"""Headless runs of the Streamlit app (skipped when Streamlit is absent)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(APP, default_timeout=180).run()


def test_app_starts_without_errors(app):
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert labels[:2] == ["Qubits", "Time steps"]
    assert "independent computational research project by Ajmal" in " ".join(c.value for c in app.caption)


@pytest.mark.slow
def test_every_preset_and_estimator_renders(app):
    for name in app.selectbox(key="a-preset").options:
        app.selectbox(key="a-preset").set_value(name).run()
        assert not app.exception, name
    for est in ["spearman", "ledoit_wolf", "partial", "remove_modes"]:
        app.selectbox(key="est").set_value(est).run()
        assert not app.exception, est


def test_switching_preset_restores_its_own_settings():
    app = AppTest.from_file(APP, default_timeout=180).run()
    app.selectbox(key="a-preset").set_value("c-common-mode").run()
    app.selectbox(key="a-preset").set_value("a-independent").run()
    edges = {m.label: m.value for m in app.metric}["Edges"]
    assert edges == "0"
