"""Smoke tests for the ICDM demo app (streamlit.testing.v1.AppTest).

Run:
    uv run python -m pytest demo/test_demo_app.py -v
"""
from __future__ import annotations

import pathlib

import pytest
from streamlit.testing.v1 import AppTest

_APP = str(pathlib.Path(__file__).parent / "demo_app.py")


def _boot(timeout: int = 600) -> AppTest:
    at = AppTest.from_file(_APP, default_timeout=timeout)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def test_app_boots_clean() -> None:
    at = _boot()
    assert not at.error


def test_reach_mode_run_and_results_persist() -> None:
    at = _boot()
    # REACH is the default mode; click Run.
    run_btns = [b for b in at.sidebar.button if "Run" in b.label]
    assert run_btns, "no Run button in reach mode sidebar"
    run_btns[0].click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error, [str(e.value) for e in at.error]
    # Results rendered: reach metrics present.
    labels = [m.label for m in at.metric]
    assert any("Dijkstra" in lbl or "Cost" in lbl for lbl in labels), labels

    # Interact with an unrelated widget: results must NOT vanish.
    at.sidebar.selectbox[-1].set_value(at.sidebar.selectbox[-1].options[1])
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["reach_result"] is not None
    labels_after = [m.label for m in at.metric]
    assert labels_after, "reach results vanished after a widget interaction"


def test_fleet_mode_benchmark() -> None:
    at = _boot()
    at.sidebar.radio[0].set_value("FLEET")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Smallest setting for speed.
    at.sidebar.slider[0].set_value(99)
    at.sidebar.slider[1].set_value(1)
    run_btns = [b for b in at.sidebar.button if "benchmark" in b.label.lower()]
    assert run_btns, "no benchmark button in fleet sidebar"
    run_btns[0].click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error, [str(e.value) for e in at.error]
    labels = [m.label for m in at.metric]
    assert any("Throughput" in lbl for lbl in labels), labels

    # Results persist across an unrelated interaction.
    at.sidebar.slider[1].set_value(2)
    at.run()
    assert not at.exception
    assert at.session_state["fleet_result"] is not None
    labels_after = [m.label for m in at.metric]
    assert any("Throughput" in lbl for lbl in labels_after), (
        "fleet results vanished after a widget interaction")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
