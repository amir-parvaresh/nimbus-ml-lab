"""Stack 2 - Data preparation & feature store.

* Athena workgroup for exploring the raw data with SQL
* Glue Data Quality ruleset (DQDL) on the messy CRM table - expect it to FAIL at first
* Glue DataBrew dataset, profile job and a cleaning recipe (publish + run it in the lab)
* SageMaker Feature Store feature group (online + offline store)
* Lambda that ingests cleaned customer records into the feature group
"""
import os

import aws_cdk as cdk
from aws_cdk import (
    aws_athena as athena,
    aws_iam as iam,
    aws_lambda as _lambda,
)
from constructs import Construct

from .config import FEATURE_GROUP, LabConfig
from .foundation_stack import FoundationStack

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DQDL = """Rules = [
    RowCount > 5000,
    IsComplete "customerid",
    Uniqueness "customerid" > 0.99,
    IsComplete "monthlycharges",
    ColumnValues "monthlycharges" between 0 and 200,
    ColumnValues "contract" in ["Month-to-month", "One year", "Two year"],
    ColumnValues "internetservice" in ["DSL", "Fiber optic", "No"],
    ColumnValues "churn" in ["Yes", "No"],
    Completeness "totalcharges" > 0.99
]"""

CATEGORICAL = ["gender", "partner", "dependents", "phoneservice", "multiplelines",
               "internetservice", "onlinesecurity", "onlinebackup", "deviceprotection",
               "techsupport", "streamingtv", "streamingmovies", "contract",
               "paperlessbilling", "paymentmethod"]


def cfn(scope, cid, rtype, props):
    """Raw CloudFormation resource - avoids depending on a specific aws-cdk-lib version."""
    return cdk.CfnResource(scope, cid, type=rtype, properties=props)


class DataPrepStack(cdk.Stack):
    def __init__(self, scope: Construct, cid: str, *, cfg: LabConfig,
                 foundation: FoundationStack, **kw) -> None:
        super().__init__(scope, cid, **kw)
        p, bucket = cfg.prefix, foundation.bucket

        # ------------------------------------------------------------- Athena
        athena.CfnWorkGroup(
            self, "WorkGroup", name=f"{p}-lab", recursive_delete_option=True,
            work_group_configuration=athena.CfnWorkGroup.WorkGroupConfigurationProperty(
                enforce_work_group_configuration=True,
                result_configuration=athena.CfnWorkGroup.ResultConfigurationProperty(
                    output_location=f"s3://{bucket.bucket_name}/athena-results/")))

        # ------------------------------------------------ Glue Data Quality
        cfn(self, "DqRuleset", "AWS::Glue::DataQualityRuleset", {
            "Name": f"{p}-crm-export-quality",
            "Description": "Quality gate for the CRM export before it may feed training",
            "Ruleset": DQDL,
            "TargetTable": {"DatabaseName": foundation.glue_db_name,
                            "TableName": foundation.raw_table_name},
        })

        # -------------------------------------------------------- DataBrew
        # S3 access is an *inline* policy on the role (not bucket.grant_read_write, which
        # creates a separate DefaultPolicy resource). The DataBrew job validates S3 access
        # when it is created, so the permissions must exist as soon as the role does.
        brew_role = iam.Role(
            self, "DataBrewRole", assumed_by=iam.ServicePrincipal("databrew.amazonaws.com"),
            managed_policies=[iam.ManagedPolicy.from_aws_managed_policy_name(
                "service-role/AWSGlueDataBrewServiceRole")],
            inline_policies={"LabBucketAccess": iam.PolicyDocument(statements=[
                iam.PolicyStatement(
                    actions=["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject",
                             "s3:DeleteObject", "s3:AbortMultipartUpload"],
                    resources=[bucket.arn_for_objects("*")]),
                iam.PolicyStatement(
                    actions=["s3:ListBucket", "s3:GetBucketLocation"],
                    resources=[bucket.bucket_arn]),
            ])})
        self.brew_role = brew_role

        dataset = cfn(self, "BrewDataset", "AWS::DataBrew::Dataset", {
            "Name": f"{p}-crm-export",
            "Format": "CSV",
            "FormatOptions": {"Csv": {"Delimiter": ",", "HeaderRow": True}},
            "Input": {"S3InputDefinition": {"Bucket": bucket.bucket_name,
                                            "Key": "raw/telco/telco_crm_export.csv"}},
        })

        profile_job = cfn(self, "BrewProfileJob", "AWS::DataBrew::Job", {
            "Name": f"{p}-crm-profile",
            "Type": "PROFILE",
            "DatasetName": f"{p}-crm-export",
            "RoleArn": brew_role.role_arn,
            "MaxCapacity": 2,
            "Timeout": 30,
            "OutputLocation": {"Bucket": bucket.bucket_name, "Key": "databrew/profile/"},
            "JobSample": {"Mode": "FULL_DATASET"},
        })
        profile_job.add_dependency(dataset)
        profile_job.node.add_dependency(brew_role)

        steps = [{"Action": {"Operation": "DELETE_DUPLICATE_ROWS"}}]
        for col in ["InternetService", "Contract", "PaymentMethod"]:
            steps.append({"Action": {"Operation": "LOWER_CASE",
                                     "Parameters": {"sourceColumn": col}}})
        for col in ["MonthlyCharges", "TotalCharges"]:
            steps.append({"Action": {"Operation": "FILL_WITH_MEDIAN",
                                     "Parameters": {"sourceColumn": col}}})
        cfn(self, "BrewRecipe", "AWS::DataBrew::Recipe", {
            "Name": f"{p}-crm-cleaning",
            "Description": "Starter recipe - open it in DataBrew, add steps "
                           "(trim whitespace, fix cents outliers), publish, then create a job",
            "Steps": steps,
        })

        # --------------------------------------------------- Feature Store
        feats = [("customer_id", "String"), ("event_time", "String"),
                 ("seniorcitizen", "Integral"), ("tenure", "Integral"),
                 ("monthlycharges", "Fractional"), ("totalcharges", "Fractional")]
        feats += [(c, "String") for c in CATEGORICAL]
        self.feature_group_name = FEATURE_GROUP
        fg = cfn(self, "FeatureGroup", "AWS::SageMaker::FeatureGroup", {
            "FeatureGroupName": FEATURE_GROUP,
            "Description": "Nimbus customer profile features (cleaned)",
            "RecordIdentifierFeatureName": "customer_id",
            "EventTimeFeatureName": "event_time",
            "FeatureDefinitions": [{"FeatureName": n, "FeatureType": t} for n, t in feats],
            "OnlineStoreConfig": {"EnableOnlineStore": True},
            "OfflineStoreConfig": {
                "S3StorageConfig": {"S3Uri": f"s3://{bucket.bucket_name}/feature-store/"},
                "DisableGlueTableCreation": False,
            },
            "RoleArn": foundation.sm_role.role_arn,
        })

        # -------------------------------------------- ingestion Lambda
        ingest = _lambda.Function(
            self, "IngestFeaturesFn",
            function_name=f"{p}-ingest-features",
            runtime=_lambda.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=_lambda.Code.from_asset(os.path.join(ROOT, "lambda", "ingest_features")),
            timeout=cdk.Duration.minutes(15),
            memory_size=1024,
            environment={"BUCKET": bucket.bucket_name, "FEATURE_GROUP": FEATURE_GROUP,
                         "DEFAULT_PREFIX": "raw/telco/"},
        )
        bucket.grant_read(ingest)
        ingest.add_to_role_policy(iam.PolicyStatement(
            actions=["sagemaker:PutRecord"],
            resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:feature-group/{FEATURE_GROUP}"]))
        ingest.node.add_dependency(fg)

        cdk.CfnOutput(self, "FeatureGroupName", value=FEATURE_GROUP)
        cdk.CfnOutput(self, "IngestFunction", value=ingest.function_name)
        cdk.CfnOutput(self, "DataBrewRoleArn", value=brew_role.role_arn)
