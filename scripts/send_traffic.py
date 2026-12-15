"""Send test traffic to the churn endpoint.

  python3 send_traffic.py                  # 200 normal requests from the hold-out test set
  python3 send_traffic.py --drift          # 300 requests that simulate a market shift
  python3 send_traffic.py --n 50 --errors  # also send malformed payloads (4xx errors)

Drift scenario: a competitor launched cheap fiber, so Nimbus's new sign-ups are mostly
short-tenure, month-to-month fiber customers with much higher monthly charges than the
training data. Model Monitor's data-quality job should flag tenure / monthlycharges.
"""
import argparse
import json
import random

import boto3

from _lab import output

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=200)
parser.add_argument("--drift", action="store_true")
parser.add_argument("--errors", action="store_true")
args = parser.parse_args()

s3 = boto3.client("s3")
smr = boto3.client("sagemaker-runtime")
bucket = output("NimbusFoundation", "BucketName")
endpoint = output("NimbusMLOps", "EndpointName")

spec = json.loads(s3.get_object(Bucket=bucket, Key="pipeline/artifacts/feature_spec.json")["Body"].read())
order = spec["order"]
rows = s3.get_object(Bucket=bucket, Key="pipeline/artifacts/baseline.csv")["Body"].read().decode().splitlines()
rnd = random.Random(7)


def drift(values):
    v = dict(zip(order, values))
    v["tenure"] = str(rnd.randint(0, 6))
    v["monthlycharges"] = f"{rnd.uniform(110, 160):.2f}"
    v["totalcharges"] = f"{float(v['tenure']) * float(v['monthlycharges']):.2f}"
    for col in order:
        if col.startswith("contract="):
            v[col] = "1" if col == "contract=month-to-month" else "0"
        if col.startswith("internetservice="):
            v[col] = "1" if col == "internetservice=fiber optic" else "0"
    return [v[c] for c in order]


high = 0
for i in range(args.n):
    values = rnd.choice(rows).split(",")
    if args.drift:
        values = drift(values)
    body = ",".join(values)
    if args.errors and i % 10 == 0:
        body = "not,a,valid,row"
    try:
        resp = smr.invoke_endpoint(EndpointName=endpoint, ContentType="text/csv", Body=body)
        p = float(resp["Body"].read().decode().strip())
        high += p >= 0.6
    except smr.exceptions.ModelError as e:
        print("model error (expected with --errors):", str(e)[:80])
print(f"sent {args.n} requests, {high} scored HIGH risk (>= 0.6)")
