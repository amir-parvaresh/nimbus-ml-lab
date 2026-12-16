"""SageMaker Model Monitor (data quality) with plain boto3.

  python3 model_monitor.py baseline   # 1. baseline job on the training features (~5 min)
  python3 model_monitor.py schedule   # 2. hourly data-quality monitoring schedule on the endpoint
  python3 model_monitor.py status     # 3. latest executions + violations report
  python3 model_monitor.py delete     # remove the schedule (do this before deleting the endpoint)
"""
import json
import sys
import time

import boto3

from _lab import output

sm = boto3.client("sagemaker")
s3 = boto3.client("s3")
region = boto3.session.Session().region_name
IMAGE_ACCOUNTS = {"us-east-1": "156813124566", "us-west-2": "159807026194",
                  "eu-central-1": "048819808253"}
IMAGE = f"{IMAGE_ACCOUNTS[region]}.dkr.ecr.{region}.amazonaws.com/sagemaker-model-monitor-analyzer"

bucket = output("NimbusFoundation", "BucketName")
role = output("NimbusFoundation", "SageMakerRoleArn")
endpoint = output("NimbusMLOps", "EndpointName")
BASELINE_OUT = f"s3://{bucket}/monitoring/baseline"
SCHEDULE = "nimbus-churn-data-quality"
CLUSTER = {"ClusterConfig": {"InstanceCount": 1, "InstanceType": "ml.m5.large", "VolumeSizeInGB": 20}}


def baseline():
    name = f"nimbus-baseline-{int(time.time())}"
    sm.create_processing_job(
        ProcessingJobName=name, RoleArn=role, ProcessingResources=CLUSTER,
        AppSpecification={"ImageUri": IMAGE},
        StoppingCondition={"MaxRuntimeInSeconds": 1800},
        Environment={"dataset_format": json.dumps({"csv": {"header": False}}),
                     "dataset_source": "/opt/ml/processing/input/baseline_dataset_input",
                     "output_path": "/opt/ml/processing/output",
                     "publish_cloudwatch_metrics": "Disabled"},
        ProcessingInputs=[{"InputName": "baseline_dataset_input", "S3Input": {
            "S3Uri": f"s3://{bucket}/pipeline/artifacts/baseline.csv",
            "LocalPath": "/opt/ml/processing/input/baseline_dataset_input",
            "S3DataType": "S3Prefix", "S3InputMode": "File"}}],
        ProcessingOutputConfig={"Outputs": [{"OutputName": "monitoring_output", "S3Output": {
            "S3Uri": BASELINE_OUT, "LocalPath": "/opt/ml/processing/output",
            "S3UploadMode": "EndOfJob"}}]})
    print("Started", name, "- waiting...")
    sm.get_waiter("processing_job_completed_or_stopped").wait(ProcessingJobName=name)
    print("Status:", sm.describe_processing_job(ProcessingJobName=name)["ProcessingJobStatus"])
    print("Baseline files:", f"{BASELINE_OUT}/statistics.json and constraints.json")


def schedule():
    sm.create_monitoring_schedule(
        MonitoringScheduleName=SCHEDULE,
        MonitoringScheduleConfig={
            "ScheduleConfig": {"ScheduleExpression": "cron(0 * ? * * *)"},   # hourly
            "MonitoringType": "DataQuality",
            "MonitoringJobDefinition": {
                "BaselineConfig": {
                    "ConstraintsResource": {"S3Uri": f"{BASELINE_OUT}/constraints.json"},
                    "StatisticsResource": {"S3Uri": f"{BASELINE_OUT}/statistics.json"}},
                "MonitoringInputs": [{"EndpointInput": {
                    "EndpointName": endpoint, "LocalPath": "/opt/ml/processing/input/endpoint",
                    "S3InputMode": "File", "S3DataDistributionType": "FullyReplicated"}}],
                "MonitoringOutputConfig": {"MonitoringOutputs": [{"S3Output": {
                    "S3Uri": f"s3://{bucket}/monitoring/reports",
                    "LocalPath": "/opt/ml/processing/output", "S3UploadMode": "Continuous"}}]},
                "MonitoringResources": CLUSTER,
                "MonitoringAppSpecification": {"ImageUri": IMAGE},
                "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
                "Environment": {"publish_cloudwatch_metrics": "Enabled"},
                "RoleArn": role,
            }})
    print(f"Schedule {SCHEDULE} created. The first execution starts at the top of the next hour.")


def status():
    execs = sm.list_monitoring_executions(MonitoringScheduleName=SCHEDULE,
                                          SortBy="ScheduledTime", SortOrder="Descending",
                                          MaxResults=5)["MonitoringExecutionSummaries"]
    for e in execs:
        print(e["ScheduledTime"], e["MonitoringExecutionStatus"], e.get("FailureReason", ""))
        if "ProcessingJobArn" in e:
            job = sm.describe_processing_job(ProcessingJobName=e["ProcessingJobArn"].split("/")[-1])
            uri = job["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["S3Uri"]
            b, k = uri.replace("s3://", "").split("/", 1)
            try:
                v = json.loads(s3.get_object(Bucket=b, Key=f"{k}/constraint_violations.json")["Body"].read())
                for item in v.get("violations", []):
                    print(f"   VIOLATION {item['feature_name']}: {item['constraint_check_type']} - "
                          f"{item['description'][:120]}")
            except s3.exceptions.NoSuchKey:
                print("   no violations file (no drift detected or job still running)")


def delete():
    sm.delete_monitoring_schedule(MonitoringScheduleName=SCHEDULE)
    print("Deleted", SCHEDULE)


{"baseline": baseline, "schedule": schedule, "status": status, "delete": delete}[sys.argv[1]]()
