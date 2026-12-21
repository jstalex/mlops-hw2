import json

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from features import MODEL, OUTPUTS, load_split
from monitoring import make_reference


def main():
    X_train, X_test, _, y_test = load_split()
    model = joblib.load(MODEL)
    with threadpool_limits(limits=2):
        predictions = model.predict(X_test)
    previous = json.loads(MODEL.with_name("report.json").read_text())
    metrics = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_f1": round(f1_score(y_test, predictions), 6),
        "test_accuracy": round(accuracy_score(y_test, predictions), 6),
        "cv_f1_hw1": previous["cv_f1"],
        "test_confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    for key in ("test_f1", "test_accuracy"):
        if metrics[key] != previous[key]:
            raise ValueError(f"{key}: результат отличается от ДЗ 1")
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUTPUTS / "reference.json").write_text(json.dumps(make_reference(X_train), indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
