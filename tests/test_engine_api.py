"""API contract, determinism, parameter sensitivity, and offline runtime tests."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest

import engine


def _assert_contract(payload: dict[str, Any]) -> None:
    json.dumps(payload, allow_nan=False)
    assert set(payload) >= {"metrics", "chart", "rows", "note", "extra"}
    assert len(payload["metrics"]) == 4
    for m in payload["metrics"]:
        assert isinstance(m["label"], str) and m["label"]
        assert m["value"] is None or (
            type(m["value"]) in (int, float) and math.isfinite(m["value"])
        )
        assert isinstance(m["unit"], str)
        assert isinstance(m["detail"], str)

    ch = payload["chart"]
    assert all(isinstance(ch[k], str) and ch[k] for k in ("title", "unit", "a", "b"))
    assert isinstance(ch["points"], list)
    for pt in ch["points"]:
        assert isinstance(pt["x"], str)
        for k in ("a", "b"):
            assert pt[k] is None or (isinstance(pt[k], (int, float)) and math.isfinite(pt[k]))

    rows = payload["rows"]
    assert isinstance(rows, list)
    if rows:
        keys = set(rows[0])
        for row in rows:
            assert set(row) == keys
            assert all(v is None or type(v) in (str, bool, int, float) for v in row.values())

    assert isinstance(payload["note"], str) and payload["note"]
    assert isinstance(payload["extra"], dict)


def test_catalog_contract() -> None:
    cat = engine.catalog()
    for k in ("title", "description", "source", "source_url", "snapshot", "methods", "controls"):
        assert cat[k], k
    assert cat["source_url"].startswith("https://")
    assert isinstance(cat["methods"], list) and len(cat["methods"]) >= 3
    assert 3 <= len(cat["controls"]) <= 6
    keys = [c["key"] for c in cat["controls"]]
    assert len(keys) == len(set(keys))
    for c in cat["controls"]:
        if c["type"] == "select":
            vals = [o["value"] for o in c["options"]]
            assert c["default"] in vals
            assert all(isinstance(v, str) for v in vals)
        elif c["type"] == "range":
            assert c["min"] <= c["default"] <= c["max"]
            assert c["step"] > 0


def test_default_analyze_offline_and_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("analyze() must run strictly offline with zero network calls.")

    monkeypatch.setattr(httpx, "Client", _no_network)
    cat = engine.catalog()
    defaults = {c["key"]: c["default"] for c in cat["controls"]}
    a = engine.analyze({})
    b = engine.analyze(defaults)
    _assert_contract(a)
    assert json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )
    assert 12 <= len(a["chart"]["points"]) <= 500
    assert len(a["rows"]) >= 20


def test_impulse_response_schema_in_extra() -> None:
    res = engine.analyze({})
    irf = res["extra"]["impulse_response"]
    assert irf["units"] == {"tau": "min", "response": "events/min", "integral": "events"}
    pairs = irf["pairs"]
    expected = {"news_to_news", "jump_to_news", "news_to_jump", "jump_to_jump"}
    assert set(pairs) == expected
    for key, info in pairs.items():
        assert set(info) >= {
            "source",
            "destination",
            "alpha",
            "beta",
            "half_life_min",
            "branching_k",
            "total_offspring",
            "direct",
            "total",
        }, key
        assert len(info["direct"]) == len(info["total"]) >= 20
        assert info["direct"][0]["tau_min"] == 0.0
        assert info["total"][-1]["tau_min"] == irf["horizon_min"]


def test_controls_change_outcomes_and_validate_inputs() -> None:
    base = engine.analyze({})
    assert engine.analyze({"category": "fomc"})["rows"] != base["rows"]
    assert engine.analyze({"jump_sigma": 4.0})["metrics"] != base["metrics"]
    ev_fit = engine.analyze({"sample": "events_only"})["extra"]["hawkes_fit"]
    assert ev_fit != base["extra"]["hawkes_fit"]
    pts_60 = engine.analyze({"horizon_min": 60})["chart"]["points"]
    assert len(pts_60) > len(base["chart"]["points"])
    assert engine.analyze({"irf_pair": "jump_to_jump"})["chart"] != base["chart"]

    with pytest.raises(ValueError):
        engine.analyze({"category": "unknown"})
    with pytest.raises(ValueError):
        engine.analyze({"jump_sigma": 9.9})
    with pytest.raises(ValueError):
        engine.analyze({"horizon_min": 5})
    with pytest.raises(ValueError):
        engine.analyze({"sample": "bad"})
    with pytest.raises(ValueError):
        engine.analyze({"irf_pair": "bad"})
