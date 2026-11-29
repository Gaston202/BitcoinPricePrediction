"""What the hosted dashboard (Render, render.yaml) relies on: runtime-only dependencies, a fast startup that
needs no build step, and a clean fallback when LightGBM cannot load."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ONLY = ("xgboost", "optuna", "statsmodels", "matplotlib", "binance", "pytest")


def _run(code: str) -> str:
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip()


def _requirement_names(path: Path) -> set[str]:
    names = set()
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-r"):
            names.add(re.split(r"[\[=<>~!]", line)[0].strip().lower())
    return names


def test_the_dashboard_imports_no_research_library():
    """requirements.txt holds the runtime only, so the app must not import what moved to requirements-dev.txt."""
    loaded = _run(
        "import sys, dashboard.app, src.agents.quant, src.agents.overview; "
        f"print(sorted(m for m in {RESEARCH_ONLY!r} if m in sys.modules))"
    )
    assert loaded == "[]"


def test_runtime_requirements_leave_out_the_research_tools():
    runtime = _requirement_names(ROOT / "requirements.txt")
    dev = _requirement_names(ROOT / "requirements-dev.txt")
    assert {"fastapi", "uvicorn", "pandas", "lightgbm"} <= runtime
    assert not runtime & {"xgboost", "optuna", "statsmodels", "matplotlib", "jupyter", "pytest", "ruff"}
    assert not runtime & dev  # each package is pinned in one file only


def test_without_lightgbm_the_app_still_runs_with_the_quant_analyst_off():
    """On a host without LightGBM's OpenMP runtime the import fails: the app must start anyway."""
    note = _run(
        "import sys; sys.modules['lightgbm'] = None\n"  # makes every `import lightgbm` fail
        "import pandas as pd, dashboard.app\n"
        "from src.agents.session import add_quant\n"
        "ind = pd.DataFrame(index=pd.date_range('2026-11-01', periods=3, freq='h', tz='UTC'))\n"
        "print(add_quant(ind, ind.index[0]))"
    )
    assert note == "quant analyst off: LightGBM could not be loaded on this server"


def _fake_startup(monkeypatch, seed, sync_enabled=True):
    """Record what the startup thread does, and leave the app's globals as they were."""
    import threading

    from dashboard import app

    calls = []
    monkeypatch.setattr(app, "_overview", {"status": "loading"})
    monkeypatch.setattr(app, "_data_ready", threading.Event())
    monkeypatch.setattr(app, "SYNC_ENABLED", sync_enabled)
    monkeypatch.setattr(app.forward_test, "seed_live_data", seed(calls))
    monkeypatch.setattr(app.updater, "start", lambda: calls.append("sync"))
    monkeypatch.setattr(app, "build_overview", lambda: calls.append("overview") or {})
    monkeypatch.setattr(app, "_evaluation", lambda: {})
    return app, calls


def test_startup_seeds_before_the_background_sync_and_the_overview(monkeypatch):
    """The seed and the sync write the same files: the sync may only start once the seed is done."""
    app, calls = _fake_startup(monkeypatch, lambda calls: lambda: calls.append("seed") or 0)
    app._startup()
    assert calls == ["seed", "sync", "overview"]
    assert app._data_ready.is_set() and app._overview["status"] == "ready"


def test_a_failed_seed_still_starts_the_app_on_the_snapshot(monkeypatch):
    def broken(calls):
        def seed():
            calls.append("seed")
            raise FileNotFoundError("frozen forward-test data missing")

        return seed

    app, calls = _fake_startup(monkeypatch, broken, sync_enabled=False)
    app._startup()
    assert calls == ["seed", "overview"]
    assert app._data_ready.is_set() and app._overview["status"] == "ready"


def test_a_session_waits_for_the_startup_seed(monkeypatch):
    import threading

    from fastapi import HTTPException

    from dashboard import app

    monkeypatch.setattr(app, "_data_ready", threading.Event())
    monkeypatch.setattr(app, "DATA_READY_TIMEOUT", 0.01)
    with pytest.raises(HTTPException) as refused:
        app.start_session(app.StartRequest(mode="replay", interval="4h"))
    assert refused.value.status_code == 503


def test_only_a_missing_lightgbm_is_blamed_on_lightgbm(monkeypatch):
    import pandas as pd

    from src.agents import session

    def no_file(*_args, **_kwargs):
        raise FileNotFoundError("selected_model.json")

    monkeypatch.setattr(session.quant, "get_model", no_file)
    ind = pd.DataFrame(index=pd.date_range("2026-11-01", periods=3, freq="h", tz="UTC"))
    hourly = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=ind.index)
    monkeypatch.setattr(session.quant, "hourly_features", lambda h: h)
    assert session.add_quant(ind, ind.index[0], hourly) == "quant analyst off (FileNotFoundError)"


def test_the_blueprint_matches_the_app():
    blueprint = (ROOT / "render.yaml").read_text()
    settings = dict(re.findall(r"^\s+(\w+): (.+)$", blueprint, flags=re.MULTILINE))
    assert settings["runtime"] == "python" and settings["region"] == "frankfurt" and settings["plan"] == "free"
    assert settings["buildCommand"] == "pip install -r requirements.txt"
    assert settings["startCommand"] == "uvicorn dashboard.app:app --host 0.0.0.0 --port $PORT"

    from fastapi.testclient import TestClient

    from dashboard.app import app

    assert settings["healthCheckPath"] in {route.path for route in app.routes}
    with TestClient(app) as client:
        assert client.get(settings["healthCheckPath"]).status_code == 200


def test_python_is_pinned_once_and_ci_uses_it():
    pinned = (ROOT / ".python-version").read_text().strip()
    assert re.fullmatch(r"3\.12\.\d+", pinned)  # numpy 2.5 needs Python 3.12
    assert 'python-version-file: ".python-version"' in (ROOT / ".github/workflows/tests.yml").read_text()
