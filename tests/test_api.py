"""HTTP contract tests for validation, lifecycle and JSON serialization."""

import pytest
from fastapi.testclient import TestClient

from api.main import MAX_REQUEST_BYTES, create_app
from app.streamlit_app import parse_batch


SCHEMA = {
    "data": {
        "features": ["Daytime/evening attendance\t", "First-year grade"],
        "integer_features": ["Daytime/evening attendance\t"],
        "target": "Target",
        "delimiter": ";",
    },
    "serving": {"max_batch_size": 2},
}
STUDENT = {"Daytime/evening attendance\t": 1, "First-year grade": 14.5}
RESULT = {
    "prediction": "Graduate",
    "dropout_probability": 0.2,
    "graduate_probability": 0.8,
}


class FakePredictor:
    """Capture what the model receives while returning a known result."""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def predict(self, rows: list[dict]) -> list[dict]:
        self.calls.append(rows)
        return [RESULT.copy() for _ in rows]


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(FakePredictor, config=SCHEMA))


def test_health_single_and_batch_use_one_loaded_model() -> None:
    predictor = FakePredictor()
    loads: list[bool] = []

    def load() -> FakePredictor:
        loads.append(True)
        return predictor

    with TestClient(create_app(load, config=SCHEMA)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_ready": True}

        response = client.post("/predict", json=STUDENT)
        assert response.status_code == 200
        assert response.json() == RESULT

        other = {**STUDENT, "First-year grade": 11.0}
        batch = client.post("/predict-batch", json={"students": [STUDENT, other]})
        assert batch.status_code == 200
        assert batch.json() == {"predictions": [RESULT, RESULT]}

    assert len(loads) == 1
    assert predictor.calls == [[STUDENT], [STUDENT, other]]


@pytest.mark.parametrize(
    "student",
    [
        {"First-year grade": 14.5},
        {**STUDENT, "private_key": "do-not-echo"},
        {**STUDENT, "Daytime/evening attendance\t": True},
        {**STUDENT, "Daytime/evening attendance\t": 1.0},
        {**STUDENT, "Daytime/evening attendance\t": 2**53},
        {**STUDENT, "First-year grade": "14.5"},
        {**STUDENT, "First-year grade": None},
    ],
)
def test_strict_validation_returns_sanitized_400(client: TestClient, student: dict) -> None:
    with client:
        response = client.post("/predict", json=student)
    assert response.status_code == 400
    assert response.json()["detail"].startswith("Request did not match")
    assert "private_key" not in response.text
    assert "do-not-echo" not in response.text


def test_non_finite_numbers_and_malformed_json_are_rejected(client: TestClient) -> None:
    with client:
        for payload in (
            '{"Daytime/evening attendance\\t":1,"First-year grade":1e999}',
            '{"secret":"unclosed',
        ):
            error = client.post(
                "/predict", content=payload, headers={"Content-Type": "application/json"}
            )
            assert error.status_code == 400
            assert "secret" not in error.text


@pytest.mark.parametrize("payload", [{"students": []}, {"students": [STUDENT] * 3}, [STUDENT]])
def test_batch_payload_is_bounded(client: TestClient, payload: object) -> None:
    with client:
        assert client.post("/predict-batch", json=payload).status_code == 400


def test_errors_in_model_are_not_exposed(caplog: pytest.LogCaptureFixture) -> None:
    class BrokenPredictor:
        def predict(self, rows: list[dict]) -> list[dict]:
            raise RuntimeError("sensitive model context")

    with TestClient(create_app(BrokenPredictor, config=SCHEMA)) as client:
        result = client.post("/predict", json=STUDENT)
    assert result.status_code == 500
    assert result.json() == {"detail": "Prediction failed. See the server logs."}
    assert "sensitive model context" not in caplog.text


def test_description_uses_the_literal_input_field_names(client: TestClient) -> None:
    with client:
        schema = client.get("/openapi.json").json()
    student = schema["components"]["schemas"]["StudentInput"]
    assert set(student["properties"]) == set(STUDENT)
    assert student["additionalProperties"] is False
    assert "422" not in schema["paths"]["/predict"]["post"]["responses"]


def test_csv_parser_keeps_aliases_and_drops_optional_target() -> None:
    rows, dropped = parse_batch(
        b"Daytime/evening attendance\t;First-year grade;Target\n1;14.5;Graduate\n",
        SCHEMA["data"],
        ";",
        2,
    )
    assert dropped is True
    assert rows == [STUDENT]


def test_csv_parser_rejects_malformed_rows() -> None:
    with pytest.raises(ValueError, match="valid number"):
        parse_batch(
            b"Daytime/evening attendance\t;First-year grade\n1;NaN\n",
            SCHEMA["data"],
            ";",
            2,
        )


def test_oversized_bodies_are_rejected_before_json_validation(client: TestClient) -> None:
    with client:
        declared = client.post("/predict", headers={"Content-Length": str(MAX_REQUEST_BYTES + 1)})
        actual = client.post(
            "/predict-batch",
            headers={"Content-Type": "application/json", "Content-Length": "1"},
            content=b" " * (MAX_REQUEST_BYTES + 1),
        )
    assert declared.status_code == actual.status_code == 413
    assert actual.json() == {"detail": "Prediction payload is too large."}


def test_single_can_include_a_local_explanation_but_batch_does_not() -> None:
    class ExplainingPredictor(FakePredictor):
        def explain(self, row: dict) -> dict:
            assert row == STUDENT
            return {
                "baseline_log_odds": 0.3,
                "graduate_log_odds": 0.5,
                "contributions": [{"feature": "First-year grade", "contribution_log_odds": 0.2}],
            }

    with TestClient(create_app(ExplainingPredictor, config=SCHEMA)) as client:
        single = client.post("/predict", json=STUDENT)
        batch = client.post("/predict-batch", json={"students": [STUDENT]})
    assert single.status_code == batch.status_code == 200
    assert single.json()["explanation"]["contributions"][0]["contribution_log_odds"] == 0.2
    assert "explanation" not in batch.json()["predictions"][0]
