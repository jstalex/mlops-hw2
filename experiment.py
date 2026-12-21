import json
import os
from tempfile import TemporaryDirectory

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from features import DATA, MODEL, OUTPUTS, RANDOM_STATE, ROOT, load_split


def main():
    config = yaml.safe_load((ROOT / "params.yaml").read_text())["experiment"]
    model = joblib.load(MODEL)
    original_c = model.get_params()["model__C"]
    X_train, _, y_train, _ = load_split()
    metrics = json.loads((OUTPUTS / "metrics.json").read_text())
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    experiment_name = "AetherGrid"
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    else:
        tracking_dir = ROOT / ".mlflow"
        tracking_dir.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{tracking_dir / 'tracking.db'}")
        if mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(
                experiment_name, artifact_location=(tracking_dir / "artifacts").as_uri(),
            )
    mlflow.set_experiment(experiment_name)
    dataset = mlflow.data.from_pandas(
        X_train.assign(slow_trip=y_train), source=str(DATA), name="AetherGrid train",
        targets="slow_trip",
    )
    runs = []
    with mlflow.start_run(run_name="Модель из ДЗ 1") as run:
        mlflow.log_input(dataset, context="training")
        mlflow.log_params({"stage": "deployed", "C": original_c, "cv_folds": 5})
        mlflow.log_metrics({key: metrics[key] for key in ("test_f1", "test_accuracy", "cv_f1_hw1")})
        mlflow.log_artifact(str(MODEL), "model")
        mlflow.log_artifact(str(OUTPUTS / "metrics.json"))
        runs.append({"role": "deployed", "run_id": run.info.run_id})

    with TemporaryDirectory(prefix="aethergrid-experiment-") as cache, threadpool_limits(limits=2):
        search = GridSearchCV(
            clone(model).set_params(memory=cache),
            {"model__C": config["logistic_c"]},
            cv=folds, scoring={"f1": "f1", "accuracy": "accuracy"}, refit=False,
            error_score="raise",
        )
        search.fit(X_train, y_train)

    for result in pd.DataFrame(search.cv_results_).to_dict("records"):
        c_value = result["params"]["model__C"]
        with mlflow.start_run(run_name=f"LogisticRegression C={c_value}") as run:
            mlflow.log_input(dataset, context="cv")
            mlflow.log_params({"stage": "cv", "C": c_value, "cv_folds": 5, "sampler": "SMOTENC"})
            mlflow.log_metrics({
                "cv_f1": result["mean_test_f1"],
                "cv_f1_std": result["std_test_f1"],
                "cv_accuracy": result["mean_test_accuracy"],
            })
            runs.append({
                "role": "cv", "C": c_value, "cv_f1": round(result["mean_test_f1"], 6),
                "run_id": run.info.run_id,
            })
    (OUTPUTS / "experiments.json").write_text(json.dumps(runs, indent=2) + "\n")
    print(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
