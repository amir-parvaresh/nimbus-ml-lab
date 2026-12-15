"""SageMaker Processing step: evaluate the trained XGBoost model on the hold-out test set.

Runs in the prebuilt XGBoost container. Writes /opt/ml/processing/evaluation/evaluation.json
in the SageMaker Model Registry "ModelQuality" format; the pipeline's Condition step reads
metrics.auc.value from it (JsonGet) to decide whether to register the model.
"""
import json
import os
import pickle
import tarfile

import numpy as np
import xgboost as xgb

BASE = "/opt/ml/processing"


def load_model():
    with tarfile.open(f"{BASE}/model/model.tar.gz") as tar:
        tar.extractall(f"{BASE}/model")
    path = f"{BASE}/model/xgboost-model"
    booster = xgb.Booster()
    try:
        booster.load_model(path)
    except Exception:                       # older containers pickle the booster
        with open(path, "rb") as f:
            booster = pickle.load(f)
    return booster


def roc_auc(y, p):
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    data = np.loadtxt(f"{BASE}/test/test.csv", delimiter=",")
    y, X = data[:, 0], data[:, 1:]
    p = load_model().predict(xgb.DMatrix(X))
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    report = {"binary_classification_metrics": {
        "auc": {"value": roc_auc(y, p), "standard_deviation": "NaN"},
        "accuracy": {"value": (tp + tn) / len(y), "standard_deviation": "NaN"},
        "precision": {"value": precision, "standard_deviation": "NaN"},
        "recall": {"value": recall, "standard_deviation": "NaN"},
        "f1": {"value": f1, "standard_deviation": "NaN"},
        "confusion_matrix": {"0": {"0": tn, "1": fp}, "1": {"0": fn, "1": tp}},
    }}
    # flat copy for the pipeline Condition step
    report["metrics"] = {"auc": {"value": report["binary_classification_metrics"]["auc"]["value"]}}
    print(json.dumps(report, indent=2))
    os.makedirs(f"{BASE}/evaluation", exist_ok=True)
    with open(f"{BASE}/evaluation/evaluation.json", "w") as f:
        json.dump(report, f)


if __name__ == "__main__":
    main()
