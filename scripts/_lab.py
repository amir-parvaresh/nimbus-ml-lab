"""Small helper: read CloudFormation stack outputs so scripts need no hard-coded IDs."""
import boto3

_cache = {}


def output(stack: str, key: str) -> str:
    if stack not in _cache:
        cf = boto3.client("cloudformation")
        outs = cf.describe_stacks(StackName=stack)["Stacks"][0].get("Outputs", [])
        _cache[stack] = {o["OutputKey"]: o["OutputValue"] for o in outs}
    try:
        return _cache[stack][key]
    except KeyError:
        raise SystemExit(f"Output {key} not found on stack {stack} - is it deployed?")
