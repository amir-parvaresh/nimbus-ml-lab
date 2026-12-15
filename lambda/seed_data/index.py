"""Custom resource: download the IBM Telco churn dataset and create a messy CRM export.

Writes:
  s3://BUCKET/reference/telco_original/telco_original.csv   untouched public dataset
  s3://BUCKET/raw/telco/telco_crm_export.csv                 same data with realistic dirt

Injected problems (deterministic, seed 42) - your job in the lab is to find and fix them:
  * ~2%   exact duplicate rows (double sync from the CRM)
  * ~1.5% blank MonthlyCharges
  * ~0.6% MonthlyCharges recorded in cents instead of dollars (x100 -> outliers)
  * ~4%   inconsistent casing in InternetService / Contract / PaymentMethod
  * ~3%   leading/trailing whitespace in PaymentMethod
  * TotalCharges blank for brand-new customers (tenure 0) - present in the original data
"""
import csv
import io
import json
import os
import random
import urllib.request

import boto3

s3 = boto3.client("s3")
BUCKET = os.environ["BUCKET"]
URL = os.environ["SOURCE_URL"]


def _messy(rows, header):
    rnd = random.Random(42)
    idx = {c: i for i, c in enumerate(header)}
    out, stats = [], {"rows_in": len(rows), "duplicates": 0, "missing_monthly": 0,
                      "cents_outliers": 0, "casing": 0, "whitespace": 0}
    for r in rows:
        r = list(r)
        r[idx["TotalCharges"]] = r[idx["TotalCharges"]].strip()       # " " -> ""
        x = rnd.random()
        if x < 0.015:
            r[idx["MonthlyCharges"]] = ""
            stats["missing_monthly"] += 1
        elif x < 0.021:
            r[idx["MonthlyCharges"]] = f"{float(r[idx['MonthlyCharges']]) * 100:.0f}"
            stats["cents_outliers"] += 1
        if rnd.random() < 0.04:
            col = rnd.choice(["InternetService", "Contract", "PaymentMethod"])
            r[idx[col]] = rnd.choice([str.lower, str.upper])(r[idx[col]])
            stats["casing"] += 1
        if rnd.random() < 0.03:
            r[idx["PaymentMethod"]] = f"  {r[idx['PaymentMethod']]} "
            stats["whitespace"] += 1
        out.append(r)
        if rnd.random() < 0.02:
            out.append(list(r))
            stats["duplicates"] += 1
    rnd.shuffle(out)
    stats["rows_out"] = len(out)
    return out, stats


def _to_csv(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode()


def handler(event, _ctx):
    print(json.dumps({k: v for k, v in event.items() if k != "ResponseURL"}))
    if event["RequestType"] == "Delete":
        return {"PhysicalResourceId": event.get("PhysicalResourceId", "seed")}

    with urllib.request.urlopen(URL, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    rows = [r for r in reader if r]

    s3.put_object(Bucket=BUCKET, Key="reference/telco_original/telco_original.csv",
                  Body=_to_csv(header, rows))
    messy, stats = _messy(rows, header)
    s3.put_object(Bucket=BUCKET, Key="raw/telco/telco_crm_export.csv",
                  Body=_to_csv(header, messy))
    print("stats", stats)
    return {"PhysicalResourceId": "seed",
            "Data": {"Stats": json.dumps(stats)}}
