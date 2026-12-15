"""Stack 3 - MLOps: training pipeline, model registry, gated deployment, monitoring hooks.

SageMaker Pipeline (defined as raw pipeline-definition JSON, no SDK needed):

  Preprocess (Processing, sklearn) -> Train (XGBoost built-in, Managed Spot)
     -> Evaluate (Processing, XGBoost) -> Condition AUC >= threshold
          -> yes: RegisterModel (PendingManualApproval)
          -> no : Fail

Approving a model package in the registry fires an EventBridge rule -> Lambda that
creates/updates the real-time endpoint (data capture ON, blue/green with auto-rollback).
"""
import json
import os

import aws_cdk as cdk
from aws_cdk import (
    aws_cloudwatch as cw,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_lambda as _lambda,
    aws_sagemaker as sagemaker,
)
from constructs import Construct

from .config import ENDPOINT_NAME, MODEL_PACKAGE_GROUP, PIPELINE_NAME, LabConfig
from .foundation_stack import FoundationStack

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _join(*values):
    return {"Std:Join": {"On": "/", "Values": list(values)}}


def pipeline_definition(cfg: LabConfig, bucket: str, role_arn: str) -> dict:
    exec_id = {"Get": "Execution.PipelineExecutionId"}
    run_root = f"s3://{bucket}/pipeline/runs"

    def s3_input(name, uri, local):
        return {"InputName": name, "AppManaged": False, "S3Input": {
            "S3Uri": uri, "LocalPath": local, "S3DataType": "S3Prefix",
            "S3InputMode": "File", "S3DataDistributionType": "FullyReplicated"}}

    def s3_output(name, uri, local):
        return {"OutputName": name, "AppManaged": False, "S3Output": {
            "S3Uri": uri, "LocalPath": local, "S3UploadMode": "EndOfJob"}}

    cluster = {"ClusterConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 1,
                                 "VolumeSizeInGB": 30}}

    preprocess = {
        "Name": "Preprocess", "Type": "Processing",
        "Arguments": {
            "ProcessingResources": cluster,
            "AppSpecification": {"ImageUri": cfg.sklearn_image(),
                                 "ContainerEntrypoint": ["python3", "/opt/ml/processing/code/preprocess.py"]},
            "RoleArn": role_arn,
            "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
            "ProcessingInputs": [
                s3_input("input", {"Get": "Parameters.InputDataUrl"}, "/opt/ml/processing/input"),
                s3_input("code", f"s3://{bucket}/code/preprocess.py", "/opt/ml/processing/code"),
            ],
            "ProcessingOutputConfig": {"Outputs": [
                s3_output("train", _join(run_root, exec_id, "train"), "/opt/ml/processing/train"),
                s3_output("validation", _join(run_root, exec_id, "validation"), "/opt/ml/processing/validation"),
                s3_output("test", _join(run_root, exec_id, "test"), "/opt/ml/processing/test"),
                # fixed path so the agent Lambda & monitoring scripts always find the latest spec
                s3_output("artifacts", f"s3://{bucket}/pipeline/artifacts", "/opt/ml/processing/artifacts"),
            ]},
        },
    }

    def channel(name):
        return {"ChannelName": name, "ContentType": "text/csv", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3DataDistributionType": "FullyReplicated",
            "S3Uri": {"Get": f"Steps.Preprocess.ProcessingOutputConfig.Outputs['{name}'].S3Output.S3Uri"}}}}

    train = {
        "Name": "Train", "Type": "Training",
        "Arguments": {
            "AlgorithmSpecification": {"TrainingImage": cfg.xgboost_image(), "TrainingInputMode": "File"},
            "RoleArn": role_arn,
            "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/pipeline/models"},
            "ResourceConfig": {"InstanceCount": 1, "VolumeSizeInGB": 30,
                               "InstanceType": {"Get": "Parameters.TrainInstanceType"}},
            # Managed Spot Training: up to ~90% cheaper; MaxWait >= MaxRuntime; checkpoints let it resume
            "EnableManagedSpotTraining": True,
            "StoppingCondition": {"MaxRuntimeInSeconds": 1800, "MaxWaitTimeInSeconds": 3600},
            "CheckpointConfig": {"S3Uri": f"s3://{bucket}/pipeline/checkpoints"},
            "HyperParameters": {
                "objective": "binary:logistic", "eval_metric": "auc",
                "num_round": "300", "early_stopping_rounds": "20",
                "max_depth": {"Get": "Parameters.MaxDepth"},
                "eta": "0.05", "subsample": "0.8", "colsample_bytree": "0.8",
                "min_child_weight": "3",
                "scale_pos_weight": {"Get": "Parameters.ScalePosWeight"},   # class imbalance
            },
            "InputDataConfig": [channel("train"), channel("validation")],
        },
    }

    evaluate = {
        "Name": "Evaluate", "Type": "Processing",
        "Arguments": {
            "ProcessingResources": cluster,
            "AppSpecification": {"ImageUri": cfg.xgboost_image(),
                                 "ContainerEntrypoint": ["python3", "/opt/ml/processing/code/evaluate.py"]},
            "RoleArn": role_arn,
            "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
            "ProcessingInputs": [
                s3_input("model", {"Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"}, "/opt/ml/processing/model"),
                s3_input("test", {"Get": "Steps.Preprocess.ProcessingOutputConfig.Outputs['test'].S3Output.S3Uri"},
                         "/opt/ml/processing/test"),
                s3_input("code", f"s3://{bucket}/code/evaluate.py", "/opt/ml/processing/code"),
            ],
            "ProcessingOutputConfig": {"Outputs": [
                s3_output("evaluation", _join(run_root, exec_id, "evaluation"), "/opt/ml/processing/evaluation")]},
        },
        "PropertyFiles": [{"PropertyFileName": "EvaluationReport", "OutputName": "evaluation",
                           "FilePath": "evaluation.json"}],
    }

    register = {
        "Name": "RegisterChurnModel", "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": MODEL_PACKAGE_GROUP,
            "ModelPackageDescription": "Nimbus churn XGBoost model",
            "ModelApprovalStatus": {"Get": "Parameters.ModelApprovalStatus"},
            "InferenceSpecification": {
                "Containers": [{"Image": cfg.xgboost_image(),
                                "ModelDataUrl": {"Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"}}],
                "SupportedContentTypes": ["text/csv"],
                "SupportedResponseMIMETypes": ["text/csv"],
                "SupportedRealtimeInferenceInstanceTypes": ["ml.m5.large", "ml.m5.xlarge", "ml.c5.large"],
                "SupportedTransformInstanceTypes": ["ml.m5.large"],
            },
            "ModelMetrics": {"ModelQuality": {"Statistics": {
                "ContentType": "application/json",
                "S3Uri": _join(run_root, exec_id, "evaluation", "evaluation.json")}}},
        },
    }

    fail = {"Name": "AucTooLow", "Type": "Fail",
            "Arguments": {"ErrorMessage": "Model AUC is below the AucThreshold parameter - not registered."}}

    condition = {
        "Name": "CheckAuc", "Type": "Condition",
        "Arguments": {
            "Conditions": [{
                "Type": "GreaterThanOrEqualTo",
                "LeftValue": {"Std:JsonGet": {
                    "PropertyFile": {"Get": "Steps.Evaluate.PropertyFiles.EvaluationReport"},
                    "Path": "metrics.auc.value"}},
                "RightValue": {"Get": "Parameters.AucThreshold"},
            }],
            "IfSteps": [register],
            "ElseSteps": [fail],
        },
    }

    return {
        "Version": "2020-12-01",
        "Metadata": {},
        "Parameters": [
            {"Name": "InputDataUrl", "Type": "String", "DefaultValue": f"s3://{bucket}/raw/telco/"},
            {"Name": "TrainInstanceType", "Type": "String", "DefaultValue": "ml.m5.large"},
            {"Name": "MaxDepth", "Type": "String", "DefaultValue": "5"},
            {"Name": "ScalePosWeight", "Type": "String", "DefaultValue": "2.7"},
            {"Name": "AucThreshold", "Type": "Float", "DefaultValue": 0.80},
            {"Name": "ModelApprovalStatus", "Type": "String", "DefaultValue": "PendingManualApproval"},
        ],
        "PipelineExperimentConfig": {
            "ExperimentName": {"Get": "Execution.PipelineName"},
            "TrialName": {"Get": "Execution.PipelineExecutionId"},
        },
        "Steps": [preprocess, train, evaluate, condition],
    }


class MLOpsStack(cdk.Stack):
    def __init__(self, scope: Construct, cid: str, *, cfg: LabConfig,
                 foundation: FoundationStack, **kw) -> None:
        super().__init__(scope, cid, **kw)
        bucket, role = foundation.bucket, foundation.sm_role

        group = sagemaker.CfnModelPackageGroup(
            self, "ModelGroup", model_package_group_name=MODEL_PACKAGE_GROUP,
            model_package_group_description="Churn models for the Nimbus retention team")

        definition = pipeline_definition(cfg, bucket.bucket_name, role.role_arn)
        pipeline = sagemaker.CfnPipeline(
            self, "Pipeline", pipeline_name=PIPELINE_NAME, role_arn=role.role_arn,
            # to_json_string resolves cross-stack tokens (bucket name, role ARN) safely
            pipeline_definition={"PipelineDefinitionBody": self.to_json_string(definition)})
        pipeline.add_dependency(group)

        # --------------------------------------------- auto-deploy on approval
        deploy_fn = _lambda.Function(
            self, "DeployOnApprovalFn",
            function_name=f"{cfg.prefix}-deploy-on-approval",
            runtime=_lambda.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=_lambda.Code.from_asset(os.path.join(ROOT, "lambda", "deploy_endpoint")),
            timeout=cdk.Duration.minutes(2),
            environment={
                "ENDPOINT_NAME": ENDPOINT_NAME,
                "ROLE_ARN": role.role_arn,
                "INSTANCE_TYPE": cfg.endpoint_instance_type,
                "CAPTURE_S3": f"s3://{bucket.bucket_name}/datacapture",
                "ROLLBACK_ALARM": f"{ENDPOINT_NAME}-5xx",
            },
        )
        deploy_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["sagemaker:CreateModel", "sagemaker:CreateEndpointConfig",
                     "sagemaker:CreateEndpoint", "sagemaker:UpdateEndpoint",
                     "sagemaker:DescribeEndpoint", "sagemaker:DescribeModelPackage",
                     "sagemaker:AddTags"],
            resources=["*"]))
        deploy_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["iam:PassRole"], resources=[role.role_arn]))

        events.Rule(
            self, "ModelApprovedRule",
            description="Deploy churn model when a package is Approved in the registry",
            event_pattern=events.EventPattern(
                source=["aws.sagemaker"],
                detail_type=["SageMaker Model Package State Change"],
                detail={"ModelPackageGroupName": [MODEL_PACKAGE_GROUP],
                        "ModelApprovalStatus": ["Approved"]}),
            targets=[targets.LambdaFunction(deploy_fn)])

        # Alarm used by blue/green auto-rollback (and handy on its own)
        cw.Alarm(
            self, "Endpoint5xxAlarm", alarm_name=f"{ENDPOINT_NAME}-5xx",
            metric=cw.Metric(namespace="AWS/SageMaker", metric_name="Invocation5XXErrors",
                             dimensions_map={"EndpointName": ENDPOINT_NAME, "VariantName": "AllTraffic"},
                             statistic="Sum", period=cdk.Duration.minutes(1)),
            threshold=1, evaluation_periods=1,
            treat_missing_data=cw.TreatMissingData.NOT_BREACHING)

        # Latency alarm for the Domain 4 monitoring exercises
        cw.Alarm(
            self, "EndpointLatencyAlarm", alarm_name=f"{ENDPOINT_NAME}-latency",
            metric=cw.Metric(namespace="AWS/SageMaker", metric_name="ModelLatency",
                             dimensions_map={"EndpointName": ENDPOINT_NAME, "VariantName": "AllTraffic"},
                             statistic="p90", period=cdk.Duration.minutes(5)),
            threshold=200_000,  # microseconds = 200 ms
            evaluation_periods=2,
            treat_missing_data=cw.TreatMissingData.NOT_BREACHING)

        cdk.CfnOutput(self, "PipelineName", value=PIPELINE_NAME)
        cdk.CfnOutput(self, "ModelPackageGroup", value=MODEL_PACKAGE_GROUP)
        cdk.CfnOutput(self, "EndpointName", value=ENDPOINT_NAME)
