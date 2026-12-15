"""Ingest customer records into the SageMaker Feature Store (online + offline).

Invoke with an optional payload:
  {"prefix": "clean/telco/", "limit": 2000}

Reads every CSV under the prefix (e.g. the DataBrew job output, or the raw export),
applies light defensive cleaning so the online store never holds garbage, and calls
PutRecord once per customer. The offline store (S3 + Glue table) is filled
asynchronously by Feature Store a few minutes later.
"""
import csv
import io
import os
from datetime import datetime, timezone

import boto3

s3 = boto3.client("s3")
fs = boto3.client("sagemaker-featurestore-runtime")
BUCKET = os.environ["BUCKET"]
FG = os.environ["FEATURE_GROUP"]

CATS = ["gender", "partner", "dependents", "phoneservice", "multiplelines",
        "internetservice", "onlinesecurity", "onlinebackup", "deviceprotection",
        "techsupport", "streamingtv", "streamingmovies", "contract",
        "paperlessbilling", "paymentmethod"]


def _num(v):
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def _rows(prefix):
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix)
    for page in pages:
        for obj in page.get("Contents", []):
            if obj["Size"] == 0 or obj["Key"].endswith((".json", "/")):
                continue
            body = s3.get_object(Bucket=BUCKET, Key=obj["Key"])["Body"].read().decode("utf-8")
            for row in csv.DictReader(io.StringIO(body)):
                yield {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}


def handler(event, _ctx):
    event = event or {}
    prefix = event.get("prefix", os.environ["DEFAULT_PREFIX"])
    limit = int(event.get("limit", 100000))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    seen, written, skipped = set(), 0, 0

    for r in _rows(prefix):
        cid = r.get("customerid")
        if not cid or cid in seen:
            skipped += 1
            continue
        seen.add(cid)
        tenure = int(_num(r.get("tenure")) or 0)
        monthly = _num(r.get("monthlycharges"))
        if monthly is not None and monthly > 500:      # cents-vs-dollars bug
            monthly = monthly / 100
        if monthly is None:
            monthly = 65.0                             # approx. dataset median
        total = _num(r.get("totalcharges"))
        if total is None:
            total = round(monthly * tenure, 2)
        record = [
            {"FeatureName": "customer_id", "ValueAsString": cid},
            {"FeatureName": "event_time", "ValueAsString": now},
            {"FeatureName": "seniorcitizen", "ValueAsString": str(int(_num(r.get("seniorcitizen")) or 0))},
            {"FeatureName": "tenure", "ValueAsString": str(tenure)},
            {"FeatureName": "monthlycharges", "ValueAsString": f"{monthly:.2f}"},
            {"FeatureName": "totalcharges", "ValueAsString": f"{total:.2f}"},
        ]
        record += [{"FeatureName": c, "ValueAsString": r.get(c, "").lower() or "unknown"}
                   for c in CATS]
        fs.put_record(FeatureGroupName=FG, Record=record)
        written += 1
        if written >= limit:
            break

    result = {"prefix": prefix, "written": written, "skipped_duplicates_or_blank": skipped}
    print(result)
    return result
