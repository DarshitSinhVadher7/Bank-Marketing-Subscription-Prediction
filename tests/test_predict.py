"""Tests for predict.py. Run:  python -m pytest   (needs models/model.joblib -> run `python train.py` first)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predict import InputValidationError, load_model, predict_customer  # noqa: E402
from src.config import ALL_FEATURES, MODEL_PATH  # noqa: E402

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run `python train.py` first")


@pytest.fixture(scope="module")
def bundle():
    return load_model()


@pytest.fixture()
def record():
    return json.loads((ROOT / "examples" / "example_customer.json").read_text())


def test_example_has_exactly_19_features_and_no_duration(record):
    assert sorted(record) == sorted(ALL_FEATURES) and "duration" not in record


def test_valid_record_returns_label_and_probability(bundle, record):
    out = predict_customer(record, bundle)
    assert out["prediction"] in {"yes", "no"}
    assert 0.0 <= out["probability_yes"] <= 1.0
    assert out["recommend_contact"] == (out["prediction"] == "yes")


def test_works_without_duration(bundle, record):
    assert "duration" not in record
    assert predict_customer(record, bundle)["warnings"] == []


def test_duration_is_ignored_with_warning(bundle, record):
    base = predict_customer(record, bundle)
    with_dur = predict_customer({**record, "duration": 9999}, bundle)
    assert with_dur["probability_yes"] == base["probability_yes"]      # value has no effect
    assert any("duration" in w and "not used" in w for w in with_dur["warnings"])


def test_unseen_category_does_not_crash(bundle, record):
    out = predict_customer({**record, "job": "astronaut"}, bundle)
    assert 0.0 <= out["probability_yes"] <= 1.0
    assert any("astronaut" in w for w in out["warnings"])


def test_missing_field_raises_clear_error(bundle, record):
    bad = dict(record)
    del bad["euribor3m"]
    with pytest.raises(InputValidationError, match="euribor3m"):
        predict_customer(bad, bundle)


def test_bad_numeric_type_raises(bundle, record):
    with pytest.raises(InputValidationError, match="age"):
        predict_customer({**record, "age": "abc"}, bundle)


def test_threshold_override(bundle, record):
    assert predict_customer(record, bundle, threshold=0.999999)["prediction"] == "no"
    assert predict_customer(record, bundle, threshold=0.000001)["prediction"] == "yes"


def test_extra_keys_ignored_with_warning(bundle, record):
    out = predict_customer({**record, "foo": 1}, bundle)
    assert any("foo" in w for w in out["warnings"])


def test_pdays_999_sentinel_is_handled(bundle, record):
    """Never-contacted customers (pdays=999) must score fine and differ from a 'contacted' one."""
    a = predict_customer({**record, "pdays": 999, "previous": 0, "poutcome": "nonexistent"}, bundle)
    b = predict_customer({**record, "pdays": 3, "previous": 1, "poutcome": "success"}, bundle)
    assert a["probability_yes"] != b["probability_yes"]


def test_api_if_fastapi_installed(record):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api

    with TestClient(api.app) as client:                      # `with` triggers the startup (model load)
        assert client.get("/health").json()["status"] == "ok"
        payload = {k: v for k, v in record.items()}
        r = client.post("/predict", json=payload)
        assert r.status_code == 200 and set(r.json()) >= {"prediction", "probability_yes", "threshold", "recommend_contact"}
        assert client.post("/predict", json={**payload, "age": "abc"}).status_code == 422
        assert client.post("/predict", json={k: v for k, v in payload.items() if k != "job"}).status_code == 422
