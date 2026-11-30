"""Tests for the domain contract and privacy-preserving drift accounting."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.data_ingestion import load_dataset, read_csv, validate_features
from src.monitoring import DEFAULT_REFERENCE, DriftMonitor, load_monitor, write_reference
from src.settings import ROOT, load_config
from src.validation import ContractViolation, load_contract


@pytest.fixture(scope="module")
def canonical() -> tuple[dict, pd.DataFrame]:
    config = load_config()
    frame, _ = load_dataset(ROOT / config["data"]["path"], config["data"])
    return config, frame


@pytest.mark.parametrize(
    ("feature", "value", "detail"),
    [
        ("Age at enrollment", -1, "range"),
        ("Age at enrollment", 21.5, "integer"),
        ("Course", 34, "category"),
        ("Gender", True, "real number"),
        ("Admission grade", np.nan, "null"),
        ("GDP", np.inf, "finite"),
        ("GDP", "0.1", "real number"),
    ],
)
def test_data_contract_rejects_invalid_values(
    canonical: tuple[dict, pd.DataFrame], feature: str, value: object, detail: str
) -> None:
    config, frame = canonical
    one = frame.head(1).assign(**{feature: value})
    with pytest.raises(ContractViolation, match=detail):
        validate_features(one, config["data"])


def test_duplicate_and_inconsistent_csv_fields_are_rejected(
    canonical: tuple, tmp_path: Path
) -> None:
    config, frame = canonical
    data = config["data"]
    fixture = tmp_path / "data.csv"
    bad = frame.head(1).assign(Target=data["graduate_label"])
    bad.columns = [bad.columns[1], *bad.columns[1:]]
    bad.to_csv(fixture, sep=";", index=False)
    with pytest.raises(ContractViolation, match="header"):
        read_csv(fixture, data)
    frame.head(1).assign(Target=data["graduate_label"]).to_csv(fixture, sep=";", index=False)
    fixture.write_text(fixture.read_text() + "1;2\n")
    with pytest.raises(ContractViolation, match="wrong number"):
        read_csv(fixture, data)


def test_domain_schema_is_present_in_openapi(canonical: tuple) -> None:
    config, _ = canonical
    schema = create_app(config=config).openapi()["components"]["schemas"]["StudentInput"]
    assert schema["properties"]["Age at enrollment"]["minimum"] == 17
    assert 34 not in schema["properties"]["Course"]["enum"]
    assert "Daytime/evening attendance\t" in schema["required"]


def test_tracked_reference_is_reproducible_from_training_only(tmp_path: Path) -> None:
    from src.evaluate import holdout

    config = load_config()
    train, test, _, _ = holdout(config)
    baseline = write_reference(train, tmp_path / "stats.json", load_contract())
    assert set(train.index).isdisjoint(test.index)
    assert baseline["sample_count"] == len(train) == 2904
    assert baseline == json.loads(DEFAULT_REFERENCE.read_text())


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def monitor(
    canonical: tuple[dict, pd.DataFrame], tmp_path: Path
) -> tuple[DriftMonitor, FakeClock, list[dict]]:
    _, frame = canonical
    clock = FakeClock()
    monitor = DriftMonitor(
        DEFAULT_REFERENCE,
        tmp_path / "predictions.jsonl",
        load_contract(),
        min_samples=20,
        min_window_samples=10,
        window_seconds=10,
        max_windows=3,
        clock=clock,
    )
    records = frame.head(30).to_dict(orient="records")
    return monitor, clock, records


def test_monitor_ignores_small_and_partial_cohorts(monitor: tuple) -> None:
    drift, clock, records = monitor
    drift.record(records[:4])
    assert drift.report()["samples"] == 0
    assert not drift.log.exists()
    clock.now += 10
    assert drift.report()["status"] == "insufficient_data"
    assert not drift.log.exists()
    drift.record(records[:10])
    assert drift.report()["samples"] == 0
    clock.now += 10
    assert drift.report()["samples"] == 10
    assert "features" not in drift.report()


def test_monitor_persists_only_bounded_aggregate_histograms(monitor: tuple) -> None:
    drift, clock, records = monitor
    for _ in range(6):
        drift.record(records)
        clock.now += 10
    result = drift.report()
    assert result["status"] == "ready"
    assert result["samples"] == 90
    assert len(result["features"]) == 36
    assert "performance is not measured" in result["caveat"]
    data = drift.log.read_text()
    items = [json.loads(line) for line in data.splitlines()]
    assert len(items) == 3
    assert all(
        set(item) == {"version", "reference", "window", "samples", "histograms"} for item in items
    )
    assert all(
        sum(histogram) == item["samples"] for item in items for histogram in item["histograms"]
    )
    assert all(word not in data for word in ("Course", "Dropout", "Graduate", "Probability"))
    if os.name != "nt":
        assert drift.log.stat().st_mode & 0o777 == 0o600
    clock.now += 40
    assert drift.report()["samples"] == 0


def test_threaded_calls_and_shared_worker_file_are_consistent(monitor: tuple) -> None:
    drift, clock, records = monitor
    second = DriftMonitor(
        DEFAULT_REFERENCE,
        drift.log,
        load_contract(),
        min_samples=20,
        min_window_samples=10,
        window_seconds=10,
        max_windows=3,
        clock=clock,
    )
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(
            executor.map(lambda i: (drift if i % 2 == 0 else second).record(records[:2]), range(20))
        )
        clock.now += 10
        list(executor.map(lambda item: item.report(), [drift, second]))
    assert drift.report()["samples"] == 40
    assert len(drift.log.read_text().splitlines()) == 2


def test_monitor_endpoint_only_tracks_accepted_requests(canonical: tuple, monitor: tuple) -> None:
    config, _ = canonical
    drift, clock, records = monitor

    class FakeModel:
        def predict(self, rows: list[dict]) -> list[dict]:
            return [
                {
                    "prediction": "Graduate",
                    "dropout_probability": 0.25,
                    "graduate_probability": 0.75,
                }
            ] * len(rows)

    app = create_app(FakeModel, config=config, monitor_factory=lambda: drift)
    with TestClient(app) as client:
        wrong = {**records[0], "Course": 34}
        response = client.post("/predict", json=wrong)
        assert response.status_code == 400
        assert "category codes" in response.json()["detail"]
        extra = client.post("/predict", json={**records[0], "private_field": "not logged"})
        assert extra.status_code == 400
        assert "not logged" not in extra.text
        assert client.post("/predict-batch", json={"students": records}).status_code == 200
        assert client.get("/monitor").json()["samples"] == 0
        clock.now += 10
        report = client.get("/monitor")
        assert report.status_code == 200
        assert report.json()["samples"] == len(records)
        assert report.json()["status"] == "ready"


def test_psi_flags_a_large_synthetic_category_shift(monitor: tuple) -> None:
    drift, clock, records = monitor
    drift.record([{**record, "Gender": 1} for record in records])
    clock.now += 10
    results = {row["feature"]: row for row in drift.report()["features"]}
    assert results["Gender"]["psi"] > 0.25
    assert results["Gender"]["status"] == "high"


def test_serving_can_select_an_alternate_reference(
    canonical: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, frame = canonical
    reference = tmp_path / "alternate.json"
    schema = load_contract()
    write_reference(frame.iloc[:125], reference, schema)
    monkeypatch.setenv("MONITORING_REFERENCE", str(reference))
    monitor = load_monitor(config, schema)
    assert monitor.reference["sample_count"] == 125
