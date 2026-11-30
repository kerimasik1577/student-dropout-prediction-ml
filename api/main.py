"""FastAPI serving layer with strict, dataset-named JSON fields."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, create_model
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.monitoring import DriftMonitor, load_monitor
from src.settings import load_config
from src.validation import ContractViolation, check_schema, load_contract

LOGGER = logging.getLogger(__name__)
MAX_BATCH_SIZE = 1_000
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_SAFE_INTEGER = 2**53 - 1
SafeInteger = Annotated[int, Field(strict=True, ge=-MAX_SAFE_INTEGER, le=MAX_SAFE_INTEGER)]
FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Probability = Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)]


class BoundedPredictionBody:
    """Enforce a byte limit before FastAPI buffers or decodes prediction JSON."""

    def __init__(self, app: ASGIApp, limit: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/").rsplit("/", 1)[-1] not in {"predict", "predict-batch"}
        ):
            await self.app(scope, receive, send)
            return

        async def reject() -> None:
            response = JSONResponse(
                status_code=413, content={"detail": "Prediction payload is too large."}
            )
            await response(scope, receive, send)

        for key, value in scope["headers"]:
            if key == b"content-length" and value.isdigit() and len(value) <= 20:
                if int(value) > self.limit:
                    await reject()
                    return

        buffer = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(buffer) + len(chunk) > self.limit:
                await reject()
                return
            buffer.extend(chunk)
            if not event.get("more_body", False):
                break
        payload = bytes(buffer)
        del buffer
        consumed = False

        async def replay() -> Message:
            nonlocal consumed
            if not consumed:
                consumed = True
                return {"type": "http.request", "body": payload, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


class PredictorLike(Protocol):
    """Interface of a fitted prediction pipeline."""

    def predict(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return one prediction and both class scores per student row."""
        ...


class Prediction(BaseModel):
    """Binary classification result, not a calibrated risk guarantee."""

    model_config = ConfigDict(extra="forbid")
    prediction: Literal["Dropout", "Graduate"]
    dropout_probability: Probability
    graduate_probability: Probability


class FeatureContribution(BaseModel):
    """One engineered feature's signed raw-score contribution."""

    model_config = ConfigDict(extra="forbid")
    feature: str
    contribution_log_odds: FiniteNumber


class LocalExplanation(BaseModel):
    """Additive attribution on the Graduate log-odds scale."""

    model_config = ConfigDict(extra="forbid")
    baseline_log_odds: FiniteNumber
    graduate_log_odds: FiniteNumber
    contributions: list[FeatureContribution]


class SinglePrediction(Prediction):
    """Single outcome prediction with optional local model explanation."""

    explanation: LocalExplanation | None = None


class BatchResponse(BaseModel):
    """Results in the order of the supplied student records."""

    predictions: list[Prediction]


class FeatureDrift(BaseModel):
    """Population-level indicator for a single raw input distribution."""

    feature: str
    psi: FiniteNumber
    status: Literal["stable", "watch", "high"]


class MonitorResponse(BaseModel):
    """Aggregate privacy-gated drift measurements and their limitations."""

    status: Literal["ready", "insufficient_data"]
    samples: int
    minimum_samples: int
    sealed_windows: int
    reference_samples: int
    method: str
    thresholds: dict[str, float]
    caveat: str
    features: list[FeatureDrift] | None = None


class HealthResponse(BaseModel):
    """Readiness of the in-process model."""

    status: Literal["ok"] = "ok"
    model_ready: Literal[True] = True


def _load_predictor() -> PredictorLike:
    """Load the default artifact from the configured model path."""
    from src.predict import Predictor

    return Predictor.load()


def _one_of(options: list[int]) -> Callable[[int], int]:
    allowed = frozenset(options)

    def validate(value: int) -> int:
        if value not in allowed:
            raise ValueError("Category is not part of the input contract")
        return value

    return validate


def _student_schema(config: dict[str, Any], contract: dict[str, Any] | None) -> type[BaseModel]:
    """Build a strict, OpenAPI-visible schema with exact dataset field names."""
    data = config["data"]
    integer_features = set(data["integer_features"])
    domains = contract["fields"] if contract else {}
    fields: dict[str, Any] = {}
    for position, name in enumerate(data["features"]):
        field_type = SafeInteger if name in integer_features else FiniteNumber
        rule = domains.get(name)
        constraints: dict[str, Any] = {}
        if rule:
            bounds = {"strict": True, "ge": rule["minimum"], "le": rule["maximum"]}
            if name in integer_features:
                field_type = Annotated[int, Field(**bounds)]
            else:
                field_type = Annotated[float, Field(allow_inf_nan=False, **bounds)]
            if "allowed" in rule:
                field_type = Annotated[field_type, AfterValidator(_one_of(rule["allowed"]))]
                constraints["json_schema_extra"] = {"enum": rule["allowed"]}
        fields[f"feature_{position}"] = (field_type, Field(alias=name, **constraints))
    return create_model("StudentInput", __config__=ConfigDict(extra="forbid"), **fields)


def create_app(
    model_loader: Callable[[], PredictorLike] | None = None,
    *,
    config: dict[str, Any] | None = None,
    monitor_factory: Callable[[], DriftMonitor] | None = None,
) -> FastAPI:
    """Construct the API, optionally supplying a model loader for tests."""
    settings = config if config is not None else load_config()
    contract_path = settings["data"].get("contract_path")
    contract = load_contract(contract_path) if contract_path else None
    if contract:
        check_schema(contract, settings["data"])
    StudentInput = _student_schema(settings, contract)
    batch_limit = settings.get("serving", {}).get("max_batch_size", MAX_BATCH_SIZE)
    if not isinstance(batch_limit, int) or not 1 <= batch_limit <= MAX_BATCH_SIZE:
        raise ValueError(f"max_batch_size must be between 1 and {MAX_BATCH_SIZE}")
    BatchInput = create_model(
        "BatchInput",
        __config__=ConfigDict(extra="forbid"),
        students=(list[StudentInput], Field(min_length=1, max_length=batch_limit)),
    )
    loader = model_loader if model_loader is not None else _load_predictor
    adapter = TypeAdapter(list[Prediction])

    @asynccontextmanager
    async def lifespan(server: FastAPI):
        try:
            server.state.predictor = loader()
        except Exception as error:
            LOGGER.error("Model could not start (%s).", type(error).__name__)
            raise RuntimeError(
                "Model could not start; check the artifact and its dependencies."
            ) from None
        LOGGER.info("Prediction model is ready.")
        server.state.monitor = None
        try:
            if monitor_factory is not None:
                server.state.monitor = monitor_factory()
            elif contract is not None:
                server.state.monitor = load_monitor(settings, contract)
        except (OSError, ValueError, KeyError, TypeError) as error:
            LOGGER.warning("Monitoring unavailable at startup (%s).", type(error).__name__)
        try:
            yield
        finally:
            del server.state.predictor
            del server.state.monitor

    server = FastAPI(
        title="Student Dropout Classification API",
        description=(
            "Research demo using first-year data. Not validated for automated student decisions."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    server.add_middleware(BoundedPredictionBody)

    @server.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        # Do not return or log raw values, unknown aliases, or request bodies.
        errors = error.errors()
        issues = len(errors)
        detail = (
            f"Request did not match the input schema ({issues} validation issue"
            f"{'s' if issues != 1 else ''}). See /docs for the required fields and types."
        )
        if any(
            issue["type"] in {"greater_than_equal", "less_than_equal", "value_error"}
            for issue in errors
        ):
            detail += (
                " Use the published field ranges and category codes."
                if contract
                else " Integer fields must be within the exact 53-bit range."
            )
        return JSONResponse(status_code=400, content={"detail": detail})

    def score(
        request: Request, records: list[dict[str, Any]], *, explain: bool = False
    ) -> tuple[list[Prediction], LocalExplanation | None]:
        """Validate model output and retain only aggregate statistics."""
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(status_code=503, detail="Prediction model is not ready.")
        explanation = None
        try:
            result = adapter.validate_python(predictor.predict(records))
            if len(result) != len(records):
                raise ValueError("Unexpected prediction count")
            explain_method = getattr(predictor, "explain", None)
            if explain and callable(explain_method):
                explanation = LocalExplanation.model_validate(explain_method(records[0]))
        except ContractViolation as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except Exception as error:
            LOGGER.error("Prediction failed (%s).", type(error).__name__)
            raise HTTPException(
                status_code=500, detail="Prediction failed. See the server logs."
            ) from None
        monitor = getattr(request.app.state, "monitor", None)
        if monitor is not None:
            try:
                monitor.record(records)
            except (OSError, ValueError, KeyError, TypeError) as error:
                LOGGER.warning("Monitoring record skipped (%s).", type(error).__name__)
        return result, explanation

    @server.get(
        "/health", response_model=HealthResponse, responses={503: {"description": "Not ready"}}
    )
    def health(request: Request) -> HealthResponse:
        """Confirm the server has a usable model loaded."""
        if getattr(request.app.state, "predictor", None) is None:
            raise HTTPException(status_code=503, detail="Prediction model is not ready.")
        return HealthResponse()

    prediction_errors = {
        400: {"description": "Invalid student payload"},
        413: {"description": "Prediction request body exceeds 4 MiB"},
        500: {"description": "Prediction failure"},
        503: {"description": "Model is not ready"},
    }

    @server.get(
        "/monitor",
        response_model=MonitorResponse,
        response_model_exclude_none=True,
        responses={503: {"description": "Monitoring unavailable"}},
    )
    def monitor(request: Request) -> dict[str, Any]:
        """Report sealed-cohort input drift, not student records or model performance."""
        checker = getattr(request.app.state, "monitor", None)
        if checker is None:
            raise HTTPException(status_code=503, detail="Monitoring is unavailable.")
        try:
            return checker.report()
        except (OSError, ValueError, KeyError, TypeError) as error:
            LOGGER.warning("Monitoring report unavailable (%s).", type(error).__name__)
            raise HTTPException(status_code=503, detail="Monitoring is unavailable.") from None

    @server.post(
        "/predict",
        response_model=SinglePrediction,
        response_model_exclude_none=True,
        responses=prediction_errors,
    )
    def predict(student: StudentInput, request: Request) -> SinglePrediction:
        """Classify a single student record, with local attribution if available."""
        predictions, explanation = score(request, [student.model_dump(by_alias=True)], explain=True)
        return SinglePrediction(**predictions[0].model_dump(), explanation=explanation)

    @server.post("/predict-batch", response_model=BatchResponse, responses=prediction_errors)
    def predict_batch(batch: BatchInput, request: Request) -> BatchResponse:
        """Classify a bounded list of student records without local attribution."""
        predictions, _ = score(request, [row.model_dump(by_alias=True) for row in batch.students])
        return BatchResponse(predictions=predictions)

    # FastAPI advertises 422 by default even with a custom validation handler.
    original_openapi = server.openapi

    def openapi_schema() -> dict[str, Any]:
        schema = original_openapi()
        for path in ("/predict", "/predict-batch"):
            responses = schema["paths"][path]["post"]["responses"]
            responses.pop("422", None)
        return schema

    server.openapi = openapi_schema
    return server


app = create_app()
