"""SageMaker Processing step: clean + feature-engineer the Nimbus CRM export.

Runs in the prebuilt scikit-learn container (pandas + numpy only).
Inputs : /opt/ml/processing/input/*.csv  (raw export or DataBrew output)
Outputs: /opt/ml/processing/train|validation|test  -> label in column 0, no header (XGBoost CSV format)
         /opt/ml/processing/artifacts/feature_spec.json -> encoding spec reused at inference time
         /opt/ml/processing/artifacts/baseline.csv     -> features only, for Model Monitor baselining
"""
import glob
import json
import os

import numpy as np
import pandas as pd

BASE = "/opt/ml/processing"
NUMERIC = ["seniorcitizen", "tenure", "monthlycharges", "totalcharges"]
CATEGORICAL = ["gender", "partner", "dependents", "phoneservice", "multiplelines",
               "internetservice", "onlinesecurity", "onlinebackup", "deviceprotection",
               "techsupport", "streamingtv", "streamingmovies", "contract",
               "paperlessbilling", "paymentmethod"]


def load() -> pd.DataFrame:
    files = [f for f in glob.glob(f"{BASE}/input/**/*", recursive=True)
             if os.path.isfile(f) and not f.endswith(".json")]
    print("input files:", files)
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files],
                   ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    for c in df.columns:                                   # trim + normalise casing
        df[c] = df[c].astype(str).str.strip()
    for c in CATEGORICAL + ["churn"]:
        df[c] = df[c].str.lower()
    df = df.drop_duplicates(subset="customerid", keep="first")
    print(f"dropped {n0 - len(df)} duplicate rows")

    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")

    cents = df["monthlycharges"] > 500                     # cents-vs-dollars bug in the CRM
    df.loc[cents, "monthlycharges"] = df.loc[cents, "monthlycharges"] / 100
    print(f"fixed {int(cents.sum())} cents outliers")

    med = df["monthlycharges"].median()
    print(f"imputing {int(df['monthlycharges'].isna().sum())} missing monthlycharges with median {med:.2f}")
    df["monthlycharges"] = df["monthlycharges"].fillna(med)
    missing_total = df["totalcharges"].isna()              # new customers: total = monthly * tenure
    df.loc[missing_total, "totalcharges"] = df.loc[missing_total, "monthlycharges"] * df.loc[missing_total, "tenure"]
    df["seniorcitizen"] = df["seniorcitizen"].fillna(0)
    df["tenure"] = df["tenure"].fillna(0)
    return df


def encode(df: pd.DataFrame):
    spec = {"numeric": NUMERIC,
            "categorical": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL}}
    cols = list(NUMERIC)
    out = df[NUMERIC].astype(float).copy()
    for c, values in spec["categorical"].items():
        for v in values:
            name = f"{c}={v}"
            out[name] = (df[c] == v).astype(int)
            cols.append(name)
    spec["order"] = cols
    y = (df["churn"] == "yes").astype(int)
    return out[cols], y, spec


def stratified_split(X, y, seed=42):
    rng = np.random.default_rng(seed)
    parts = {"train": [], "validation": [], "test": []}
    for cls in (0, 1):
        idx = rng.permutation(np.where(y.values == cls)[0])
        a, b = int(0.7 * len(idx)), int(0.85 * len(idx))
        parts["train"] += idx[:a].tolist()
        parts["validation"] += idx[a:b].tolist()
        parts["test"] += idx[b:].tolist()
    return {k: rng.permutation(v) for k, v in parts.items()}


def main():
    df = clean(load())
    X, y, spec = encode(df)
    print(f"{len(X)} rows, {X.shape[1]} features, churn rate {y.mean():.3f}")
    spec["churn_rate"] = float(y.mean())
    spec["scale_pos_weight"] = float((y == 0).sum() / max((y == 1).sum(), 1))

    for name, idx in stratified_split(X, y).items():
        os.makedirs(f"{BASE}/{name}", exist_ok=True)
        part = pd.concat([y.iloc[idx].reset_index(drop=True),
                          X.iloc[idx].reset_index(drop=True)], axis=1)
        part.to_csv(f"{BASE}/{name}/{name}.csv", header=False, index=False)
        print(name, part.shape, "positives:", int(part.iloc[:, 0].sum()))

    os.makedirs(f"{BASE}/artifacts", exist_ok=True)
    with open(f"{BASE}/artifacts/feature_spec.json", "w") as f:
        json.dump(spec, f, indent=2)
    X.to_csv(f"{BASE}/artifacts/baseline.csv", header=False, index=False)


if __name__ == "__main__":
    main()
