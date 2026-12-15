"""EventBridge target: deploy an approved model package to the real-time endpoint.

* First approval  -> CreateEndpoint
* Later approvals -> UpdateEndpoint with a blue/green deployment guardrail
  (all-at-once traffic shift, 5 min baking period, auto-rollback on the 5xx alarm).
  With >= 2 instances you could switch TrafficRoutingConfiguration to CANARY or LINEAR.
Data capture (input + output, 100%) is enabled for Model Monitor.
"""
import os
import time

import boto3

sm = boto3.client("sagemaker")
ENDPOINT = os.environ["ENDPOINT_NAME"]


def handler(event, _ctx):
    detail = event["detail"]
    pkg_arn = detail["ModelPackageArn"]
    version = pkg_arn.rsplit("/", 1)[-1]
    suffix = f"v{version}-{int(time.time())}"
    print("Deploying", pkg_arn)

    model_name = f"nimbus-churn-{suffix}"
    sm.create_model(ModelName=model_name, ExecutionRoleArn=os.environ["ROLE_ARN"],
                    PrimaryContainer={"ModelPackageName": pkg_arn})

    config_name = f"nimbus-churn-cfg-{suffix}"
    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic", "ModelName": model_name,
            "InstanceType": os.environ["INSTANCE_TYPE"], "InitialInstanceCount": 1,
        }],
        DataCaptureConfig={
            "EnableCapture": True, "InitialSamplingPercentage": 100,
            "DestinationS3Uri": os.environ["CAPTURE_S3"],
            "CaptureOptions": [{"CaptureMode": "Input"}, {"CaptureMode": "Output"}],
            "CaptureContentTypeHeader": {"CsvContentTypes": ["text/csv"]},
        },
    )

    try:
        status = sm.describe_endpoint(EndpointName=ENDPOINT)["EndpointStatus"]
    except sm.exceptions.ClientError:
        status = None

    if status is None:
        sm.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=config_name)
        action = "created"
    else:
        sm.update_endpoint(
            EndpointName=ENDPOINT, EndpointConfigName=config_name,
            DeploymentConfig={
                "BlueGreenUpdatePolicy": {
                    "TrafficRoutingConfiguration": {"Type": "ALL_AT_ONCE",
                                                    "WaitIntervalInSeconds": 300},
                    "TerminationWaitInSeconds": 120,
                    "MaximumExecutionTimeoutInSeconds": 1800,
                },
                "AutoRollbackConfiguration": {
                    "Alarms": [{"AlarmName": os.environ["ROLLBACK_ALARM"]}]},
            })
        action = "updated (blue/green)"
    print(f"Endpoint {ENDPOINT} {action} with {config_name}")
    return {"endpoint": ENDPOINT, "action": action, "config": config_name}
