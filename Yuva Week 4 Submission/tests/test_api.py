import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from app import app  # noqa: E402

client = app.test_client()
GOOD = {
    "age": 21,
    "study_hours_per_day": 5,
    "attendance_pct": 85,
    "department": "Computer Science",
    "learning_mode": "Offline",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"


def test_home_page_loads():
    assert client.get("/").status_code == 200


def test_valid_prediction():
    r = client.post("/predict", json=GOOD)
    d = r.get_json()
    assert r.status_code == 200
    assert 0 <= d["predicted_final_score"] <= 100
    assert 0 <= d["pass_probability"] <= 1
    assert d["predicted_result"] in ("Pass", "Not pass")


def test_more_study_means_higher_score():
    low = client.post("/predict", json={**GOOD, "study_hours_per_day": 1.5}).get_json()
    high = client.post("/predict", json={**GOOD, "study_hours_per_day": 6.5}).get_json()
    assert high["predicted_final_score"] > low["predicted_final_score"]
    assert high["pass_probability"] > low["pass_probability"]


def test_missing_field_rejected():
    bad = dict(GOOD)
    bad.pop("attendance_pct")
    assert client.post("/predict", json=bad).status_code == 400


def test_bad_category_rejected():
    assert (
        client.post("/predict", json={**GOOD, "department": "Astrology"}).status_code
        == 400
    )


def test_out_of_range_rejected():
    assert (
        client.post("/predict", json={**GOOD, "attendance_pct": 140}).status_code == 400
    )


def test_non_json_rejected():
    assert client.post("/predict", data="hello").status_code == 400


def test_outside_training_range_warns():
    d = client.post("/predict", json={**GOOD, "study_hours_per_day": 12}).get_json()
    assert d["warnings"]
