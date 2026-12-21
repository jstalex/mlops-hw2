import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
from prometheus_client.parser import text_string_to_metric_families
from threadpoolctl import threadpool_limits

from features import MODEL, OUTPUTS, make_features, read_trips


def call(base, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = Request(base + path, data=data, headers=headers)
    try:
        with urlopen(request, timeout=15) as response:
            return response.status, response.read(), response.headers
    except HTTPError as error:
        return error.code, error.read(), error.headers


def read_metrics(base):
    status, body, _ = call(base, "/metrics")
    assert status == 200
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(body.decode())
        for sample in family.samples
    }


def select(metrics, name, **labels):
    return metrics[name, tuple(sorted(labels.items()))]


def main():
    parser = argparse.ArgumentParser(description="Проверка сервиса в Minikube")
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "minikube.json")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    health_status, health_body, _ = call(base, "/health")
    assert health_status == 200 and json.loads(health_body)["status"] == "ok"
    before = read_metrics(base)

    numeric = ["start_lat", "start_lon", "end_lat", "end_lon", "distance_km"]
    columns = ["timestamp", *numeric, "traffic", "weather", "vehicle_type"]
    trips = read_trips()[columns].sample(300, random_state=42).to_dict("records")
    first = trips[0]
    status, body, headers = call(base, "/predict", first)
    prediction = json.loads(body)
    assert status == 200 and headers.get("X-Request-ID")
    frame = make_features(pd.DataFrame([first]))
    with threadpool_limits(limits=1):
        model = joblib.load(MODEL)
        assert prediction["slow_trip"] == int(model.predict(frame)[0])
        assert np.isclose(prediction["probability"], model.predict_proba(frame)[0, 1])

    status, _, _ = call(base, "/predict", {**first, "traffic": "Invalid"})
    assert status == 422
    for trip in trips:
        status, _, _ = call(base, "/predict", {**trip, "traffic": "High", "weather": "Fog"})
        assert status == 200

    after = read_metrics(base)
    request_counter = "aethergrid_prediction_requests_total"
    counts = {
        status_class: int(select(after, request_counter, status_class=status_class)
                          - select(before, request_counter, status_class=status_class))
        for status_class in ("2xx", "4xx", "5xx")
    }
    assert counts == {"2xx": 301, "4xx": 1, "5xx": 0}
    samples = "aethergrid_prediction_duration_seconds_count"
    assert select(after, samples) - select(before, samples) == 302
    drift = sorted(
        dict(labels)["feature"] for (metric, labels), value in after.items()
        if metric == "aethergrid_drift_retrain_review" and value == 1
    )
    assert {"traffic", "weather"} <= set(drift)

    result = {
        "health_http": health_status, "invalid_prediction_http": 422,
        "offline_prediction_matches": True, "example": prediction,
        "request_id": headers["X-Request-ID"],
        "requests_by_status": counts,
        "completed_drift_windows": int(select(after, "aethergrid_drift_windows_total")),
        "retrain_review": drift,
    }
    text = json.dumps(result, indent=2) + "\n"
    args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
