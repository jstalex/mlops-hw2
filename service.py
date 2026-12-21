import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter
from typing import Literal
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from pydantic import BaseModel, ConfigDict, Field

from features import MODEL, OUTPUTS, make_features
from monitoring import PSI_THRESHOLD, WINDOW_SIZE, DriftMonitor

logger = logging.getLogger("uvicorn.error")


class DriftMetrics:
    def __init__(self, monitor):
        self.monitor = monitor

    def collect(self):
        current = self.monitor.snapshot()
        psi = GaugeMetricFamily(
            "aethergrid_drift_psi", "PSI in the last complete window.", labels=["feature"],
        )
        review = GaugeMetricFamily(
            "aethergrid_drift_retrain_review", "PSI exceeded the threshold in two consecutive windows.",
            labels=["feature"],
        )
        for feature in self.monitor.reference:
            if feature in current["psi"]:
                psi.add_metric([feature], current["psi"][feature])
            review.add_metric([feature], int(feature in current["retrain_review"]))
        yield psi
        yield review
        yield GaugeMetricFamily("aethergrid_drift_psi_threshold", "PSI review threshold.", value=PSI_THRESHOLD)
        yield GaugeMetricFamily("aethergrid_drift_window_size", "Predictions per drift window.", value=WINDOW_SIZE)
        yield GaugeMetricFamily("aethergrid_drift_window_pending", "Predictions in the open window.", value=current["pending"])
        yield CounterMetricFamily(
            "aethergrid_drift_windows", "Completed drift windows.", value=current["completed_windows"],
        )


class Trip(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    timestamp: datetime
    start_lat: float = Field(ge=-90, le=90)
    start_lon: float = Field(ge=-180, le=180)
    end_lat: float = Field(ge=-90, le=90)
    end_lon: float = Field(ge=-180, le=180)
    distance_km: float = Field(ge=0)
    traffic: Literal["Low", "Medium", "High"]
    weather: Literal["Clear", "Fog", "Rain"]
    vehicle_type: Literal["Bus", "Car", "Bike"]


@asynccontextmanager
async def lifespan(app):
    app.state.model = joblib.load(MODEL)
    app.state.monitor = DriftMonitor(json.loads((OUTPUTS / "reference.json").read_text()))
    registry = CollectorRegistry()
    app.state.requests = Counter(
        "aethergrid_prediction_requests", "Prediction requests by HTTP status class.",
        ["status_class"], registry=registry,
    )
    for status_class in ("2xx", "4xx", "5xx"):
        app.state.requests.labels(status_class)
    app.state.duration = Histogram(
        "aethergrid_prediction_duration_seconds", "Time spent handling a prediction request.",
        buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5), registry=registry,
    )
    registry.register(DriftMetrics(app.state.monitor))
    app.state.registry = registry
    yield


app = FastAPI(title="AetherGrid", version="2", lifespan=lifespan)


@app.middleware("http")
async def track_prediction(request: Request, call_next):
    if request.url.path != "/predict" or request.method != "POST":
        return await call_next(request)

    start = perf_counter()
    request_id = str(uuid4())
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Prediction failed (%s)", request_id)
        response = JSONResponse({"detail": "Prediction failed"}, status_code=500)

    duration = perf_counter() - start
    request.app.state.requests.labels(f"{response.status_code // 100}xx").inc()
    request.app.state.duration.observe(duration)
    logger.info(json.dumps({
        "event": "prediction",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "model_version": app.version,
        "status": response.status_code,
        "latency_ms": round(duration * 1000, 2),
        **getattr(request.state, "prediction", {}),
    }))
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.version}


@app.post("/predict")
def predict(trip: Trip, request: Request):
    frame = make_features(pd.DataFrame([trip.model_dump()]))
    probabilities = app.state.model.predict_proba(frame)[0]
    prediction = {
        "slow_trip": int(app.state.model.classes_[probabilities.argmax()]),
        "probability": float(probabilities[1]),
    }
    app.state.monitor.record_features(frame.iloc[0].to_dict())
    request.state.prediction = prediction
    return prediction


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(app.state.registry), media_type=CONTENT_TYPE_LATEST)
