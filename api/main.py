"""FastAPI serving layer with strict, dataset-named JSON fields."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, create_model
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.settings import load_config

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
            response = JSONResponse(status_code=413, content={"detail": "Prediction payload is too large."})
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


class BatchResponse(BaseModel):
    """Results in the order of the supplied student records."""

    predictions: list[Prediction]


class HealthResponse(BaseModel):
    """Readiness of the in-process model."""

    status: Literal["ok"] = "ok"
    model_ready: Literal[True] = True


def _load_predictor() -> PredictorLike:
    """Load the default artifact from the configured model path."""
    from src.predict import Predictor

    return Predictor.load()


def _student_schema(config: dict[str, Any]) -> type[BaseModel]:
    """Build an OpenAPI-visible schema from the canonical dataset contract."""
    data = config["data"]
    integer_features = set(data["integer_features"])
    fields = {
        f"feature_{position}": (
            SafeInteger if name in integer_features else FiniteNumber,
            Field(alias=name),
        )
        for position, name in enumerate(data["features"])
    }
    return create_model(
        "StudentInput",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def create_app(
    model_loader: Callable[[], PredictorLike] | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> FastAPI:
    """Construct the API, optionally supplying a model loader for tests."""
    settings = config if config is not None else load_config()
    StudentInput = _student_schema(settings)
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
            raise RuntimeError("Model could not start; check the artifact and its dependencies.") from None
        LOGGER.info("Prediction model is ready.")
        try:
            yield
        finally:
            del server.state.predictor

    server = FastAPI(
        title="Student Dropout Classification API",
        description=(
            "Research demo using first-year data. "
            "Not validated for automated student decisions."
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
        if any(issue["type"] in {"greater_than_equal", "less_than_equal"} for issue in errors):
            detail += " Integer fields must be within the exact 53-bit range."
        return JSONResponse(status_code=400, content={"detail": detail})

    def score(request: Request, rows: list[BaseModel]) -> list[Prediction]:
        """Validate the adapter's return before serializing it to clients."""
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(status_code=503, detail="Prediction model is not ready.")
        try:
            result = adapter.validate_python(
                predictor.predict([row.model_dump(by_alias=True) for row in rows])
            )
            if len(result) != len(rows):
                raise ValueError("Unexpected prediction count")
            return result
        except Exception as error:
            LOGGER.error("Prediction failed (%s).", type(error).__name__)
            raise HTTPException(
                status_code=500, detail="Prediction failed. See the server logs."
            ) from None

    @server.get("/health", response_model=HealthResponse, responses={503: {"description": "Not ready"}})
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

    @server.post("/predict", response_model=Prediction, responses=prediction_errors)
    def predict(student: StudentInput, request: Request) -> Prediction:
        """Classify a single student record."""
        return score(request, [student])[0]

    @server.post("/predict-batch", response_model=BatchResponse, responses=prediction_errors)
    def predict_batch(batch: BatchInput, request: Request) -> BatchResponse:
        """Classify a bounded list of student records."""
        return BatchResponse(predictions=score(request, batch.students))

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
