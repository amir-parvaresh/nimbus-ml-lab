"""Bedrock Agent action group (function-schema style) for the Retention Copilot."""
import json
import os
import time
from datetime import datetime, timedelta, timezone

import boto3

fs = boto3.client("sagemaker-featurestore-runtime")
smr = boto3.client("sagemaker-runtime")
s3 = boto3.client("s3")
table = boto3.resource("dynamodb").Table(os.environ["OFFERS_TABLE"])

_SPEC = None

# Eligibility rules mirror knowledge_docs/retention-offers-playbook.md
OFFERS = {
    "LOYAL12": lambda c: c["contract"] == "month-to-month",
    "AUTOPAY5": lambda c: c["paymentmethod"] in ("electronic check", "mailed check"),
    "FIBERFIX": lambda c: c["internetservice"] == "fiber optic",
    "SECUREPACK": lambda c: c["internetservice"] != "no" and
                            "no" in (c["onlinesecurity"], c["techsupport"]),
    "SENIORCARE": lambda c: c["seniorcitizen"] == "1",
}


def _profile(cid):
    rec = fs.get_record(FeatureGroupName=os.environ["FEATURE_GROUP"], RecordIdentifierValueAsString=cid)
    if "Record" not in rec:
        return None
    return {f["FeatureName"]: f["ValueAsString"] for f in rec["Record"]}


def _spec():
    global _SPEC
    if _SPEC is None:
        body = s3.get_object(Bucket=os.environ["BUCKET"], Key=os.environ["SPEC_KEY"])["Body"].read()
        _SPEC = json.loads(body)
    return _SPEC


def _encode(c, spec):
    vals = []
    for col in spec["order"]:
        if "=" in col:
            name, value = col.split("=", 1)
            vals.append("1" if c.get(name, "") == value else "0")
        else:
            vals.append(str(float(c.get(col, 0) or 0)))
    return ",".join(vals)


def _heuristic(c):
    score = 0.15
    score += 0.25 if c["contract"] == "month-to-month" else -0.1
    score += 0.15 if c["internetservice"] == "fiber optic" else 0
    score += 0.10 if c["paymentmethod"] == "electronic check" else 0
    score += 0.10 if int(c["tenure"]) < 12 else -0.05
    return max(0.01, min(0.99, score))


def _risk(cid):
    c = _profile(cid)
    if not c:
        return {"error": f"customer {cid} not found in feature store"}
    try:
        payload = _encode(c, _spec())
        out = smr.invoke_endpoint(EndpointName=os.environ["ENDPOINT_NAME"],
                                  ContentType="text/csv", Body=payload)
        prob, source = float(out["Body"].read().decode().strip().split(",")[0]), "sagemaker-endpoint"
    except Exception as e:  # endpoint not deployed yet, spec missing, ...
        print("model unavailable, using heuristic:", repr(e))
        prob, source = _heuristic(c), "heuristic-fallback (endpoint offline)"
    band = "HIGH" if prob >= 0.6 else "MEDIUM" if prob >= 0.3 else "LOW"
    return {"customer_id": cid, "churn_probability": round(prob, 3), "risk_band": band,
            "scored_by": source}


def _create_offer(cid, code, notes):
    code = (code or "").upper().strip()
    c = _profile(cid)
    if not c:
        return {"error": f"customer {cid} not found"}
    if code not in OFFERS:
        return {"error": f"unknown offer code {code}. Valid codes: {sorted(OFFERS)}"}
    if not OFFERS[code](c):
        return {"error": f"customer {cid} is not eligible for {code} under the playbook"}
    since = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
    recent = table.query(KeyConditionExpression="customer_id = :c AND created_at > :s",
                         ExpressionAttributeValues={":c": cid, ":s": since})["Items"]
    if recent:
        return {"error": f"customer already received {recent[0]['offer_code']} in the last 90 days"}
    item = {"customer_id": cid, "created_at": datetime.now(timezone.utc).isoformat(),
            "offer_code": code, "notes": notes or "", "status": "PENDING_CUSTOMER_ACCEPTANCE"}
    table.put_item(Item=item)
    return {"result": "offer recorded", **item}


def handler(event, _ctx):
    print(json.dumps(event))
    fn = event["function"]
    params = {p["name"]: p["value"] for p in event.get("parameters", [])}
    cid = params.get("customer_id", "").strip().upper()
    t0 = time.time()
    if fn == "get_customer_profile":
        result = _profile(cid) or {"error": f"customer {cid} not found"}
        result.pop("event_time", None)
    elif fn == "predict_churn_risk":
        result = _risk(cid)
    elif fn == "create_retention_offer":
        result = _create_offer(cid, params.get("offer_code"), params.get("notes"))
    else:
        result = {"error": f"unknown function {fn}"}
    print(f"{fn} took {time.time() - t0:.2f}s -> {result}")
    return {
        "messageVersion": "1.0",
        "response": {
            "actionGroup": event["actionGroup"],
            "function": fn,
            "functionResponse": {"responseBody": {"TEXT": {"body": json.dumps(result)}}},
        },
    }
