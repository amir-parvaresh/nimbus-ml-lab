"""Stack 1 - Foundation.

* S3 data lake bucket (raw / reference / knowledge / code / pipeline outputs)
* Seed custom resource: downloads the public IBM Telco Customer Churn dataset from
  GitHub and turns it into a realistically *messy* "CRM export" (duplicates, missing
  values, cents-vs-dollars outliers, inconsistent casing, stray whitespace).
* Knowledge-base documents, evaluation dataset and pipeline code uploaded to S3.
* Glue Data Catalog: database, explicit table on the messy export, crawler on the
  clean reference copy (to compare schema inference vs a hand-written schema).
* SageMaker AI domain + user profile, with Canvas (Data Wrangler) permissions.
"""
import os

import aws_cdk as cdk
from aws_cdk import (
    aws_ec2 as ec2,
    aws_glue as glue,
    aws_iam as iam,
    aws_lambda as _lambda,
    aws_s3 as s3,
    aws_s3_deployment as s3deploy,
    aws_sagemaker as sagemaker,
    custom_resources as cr,
)
from constructs import Construct

from .config import LabConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TELCO_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
             "master/data/Telco-Customer-Churn.csv")

TELCO_COLUMNS = [
    ("customerid", "string"), ("gender", "string"), ("seniorcitizen", "int"),
    ("partner", "string"), ("dependents", "string"), ("tenure", "int"),
    ("phoneservice", "string"), ("multiplelines", "string"), ("internetservice", "string"),
    ("onlinesecurity", "string"), ("onlinebackup", "string"), ("deviceprotection", "string"),
    ("techsupport", "string"), ("streamingtv", "string"), ("streamingmovies", "string"),
    ("contract", "string"), ("paperlessbilling", "string"), ("paymentmethod", "string"),
    ("monthlycharges", "double"), ("totalcharges", "double"), ("churn", "string"),
]


class FoundationStack(cdk.Stack):
    def __init__(self, scope: Construct, cid: str, *, cfg: LabConfig, **kw) -> None:
        super().__init__(scope, cid, **kw)
        p = cfg.prefix

        # ------------------------------------------------------------------ S3
        self.bucket = s3.Bucket(
            self, "DataLake",
            bucket_name=f"{p}-ml-lab-{self.account}-{self.region}",
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            versioned=True,                      # data versioning (exam topic)
            event_bridge_enabled=True,           # lets the RAG stack auto-sync the KB on new docs
            removal_policy=cdk.RemovalPolicy.DESTROY,
            auto_delete_objects=True,
            cors=[s3.CorsRule(                   # Canvas / Data Wrangler browser uploads
                allowed_methods=[s3.HttpMethods.POST, s3.HttpMethods.PUT, s3.HttpMethods.GET],
                allowed_origins=["*"], allowed_headers=["*"],
                exposed_headers=["ETag", "x-amz-delete-marker", "x-amz-id-2",
                                 "x-amz-request-id", "x-amz-server-side-encryption",
                                 "x-amz-version-id"])],
        )

        # ------------------------------------------------- SageMaker exec role
        self.sm_role = iam.Role(
            self, "SageMakerExecutionRole",
            role_name=f"{p}-sagemaker-execution-role",
            assumed_by=iam.CompositePrincipal(
                iam.ServicePrincipal("sagemaker.amazonaws.com"),
                iam.ServicePrincipal("forecast.amazonaws.com"),   # Canvas time-series features
            ),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess"),
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerCanvasFullAccess"),
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerCanvasDataPrepFullAccess"),
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerCanvasAIServicesAccess"),
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFeatureStoreAccess"),
            ],
        )
        self.bucket.grant_read_write(self.sm_role)
        self.sm_role.add_to_policy(iam.PolicyStatement(
            actions=["iam:PassRole"], resources=[self.sm_role.role_arn]))
        self.sm_role.add_to_policy(iam.PolicyStatement(   # Feature Store offline store -> Glue table
            actions=["glue:CreateDatabase", "glue:GetDatabase", "glue:CreateTable",
                     "glue:GetTable", "glue:UpdateTable", "glue:GetPartitions",
                     "glue:BatchCreatePartition"],
            resources=["*"]))
        self.sm_role.add_to_policy(iam.PolicyStatement(   # Canvas gen-AI data prep chat / FM access
            actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
            resources=["*"]))

        # -------------------------------------------------- seed data (custom resource)
        seed_fn = _lambda.Function(
            self, "SeedDataFn",
            runtime=_lambda.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=_lambda.Code.from_asset(os.path.join(ROOT, "lambda", "seed_data")),
            timeout=cdk.Duration.minutes(5),
            memory_size=512,
            environment={"BUCKET": self.bucket.bucket_name, "SOURCE_URL": TELCO_URL},
        )
        self.bucket.grant_read_write(seed_fn)
        provider = cr.Provider(self, "SeedProvider", on_event_handler=seed_fn)
        seed = cdk.CustomResource(self, "SeedData", service_token=provider.service_token,
                                  properties={"version": "1"})

        # Static assets: KB docs, eval dataset, pipeline code
        s3deploy.BucketDeployment(
            self, "KnowledgeDocs",
            sources=[s3deploy.Source.asset(os.path.join(ROOT, "knowledge_docs"))],
            destination_bucket=self.bucket, destination_key_prefix="knowledge/")
        s3deploy.BucketDeployment(
            self, "EvalData",
            sources=[s3deploy.Source.asset(os.path.join(ROOT, "eval"))],
            destination_bucket=self.bucket, destination_key_prefix="eval/")
        s3deploy.BucketDeployment(
            self, "PipelineCode",
            sources=[s3deploy.Source.asset(os.path.join(ROOT, "pipeline_code"))],
            destination_bucket=self.bucket, destination_key_prefix="code/")

        # -------------------------------------------------------- Glue catalog
        self.glue_db_name = f"{p}_lab"
        db = glue.CfnDatabase(self, "GlueDb", catalog_id=self.account,
                              database_input=glue.CfnDatabase.DatabaseInputProperty(
                                  name=self.glue_db_name,
                                  description="Nimbus Telecom ML lab"))

        # Explicit schema for the messy CRM export (LazySimpleSerDe -> empty numerics become NULL)
        self.raw_table_name = "raw_telco_crm"
        raw_table = glue.CfnTable(
            self, "RawTable", catalog_id=self.account, database_name=self.glue_db_name,
            table_input=glue.CfnTable.TableInputProperty(
                name=self.raw_table_name,
                table_type="EXTERNAL_TABLE",
                parameters={"classification": "csv", "skip.header.line.count": "1"},
                storage_descriptor=glue.CfnTable.StorageDescriptorProperty(
                    location=f"s3://{self.bucket.bucket_name}/raw/telco/",
                    input_format="org.apache.hadoop.mapred.TextInputFormat",
                    output_format="org.apache.hadoop.hive.ql.io.HiveIgnoreKeyTextOutputFormat",
                    serde_info=glue.CfnTable.SerdeInfoProperty(
                        serialization_library="org.apache.hadoop.hive.serde2.lazy.LazySimpleSerDe",
                        parameters={"field.delim": ","}),
                    columns=[glue.CfnTable.ColumnProperty(name=n, type=t)
                             for n, t in TELCO_COLUMNS],
                )))
        raw_table.add_dependency(db)

        # Crawler on the untouched reference copy - compare its inferred schema with ours
        glue_role = iam.Role(
            self, "GlueRole", assumed_by=iam.ServicePrincipal("glue.amazonaws.com"),
            managed_policies=[iam.ManagedPolicy.from_aws_managed_policy_name(
                "service-role/AWSGlueServiceRole")])
        self.bucket.grant_read(glue_role)
        self.glue_role = glue_role
        crawler = glue.CfnCrawler(
            self, "ReferenceCrawler", name=f"{p}-reference-crawler",
            role=glue_role.role_arn, database_name=self.glue_db_name, table_prefix="ref_",
            targets=glue.CfnCrawler.TargetsProperty(s3_targets=[
                glue.CfnCrawler.S3TargetProperty(
                    path=f"s3://{self.bucket.bucket_name}/reference/telco_original/")]))
        crawler.add_dependency(db)

        # --------------------------------------------- VPC + SageMaker domain
        # Public subnets only (no NAT gateway) keeps the lab cheap. In production you
        # would use private subnets + VPC endpoints and AppNetworkAccessType=VpcOnly.
        vpc = ec2.Vpc(self, "LabVpc", max_azs=2, nat_gateways=0,
                      subnet_configuration=[ec2.SubnetConfiguration(
                          name="public", subnet_type=ec2.SubnetType.PUBLIC, cidr_mask=24)])

        domain = sagemaker.CfnDomain(
            self, "Domain",
            domain_name=f"{p}-ml-lab",
            auth_mode="IAM",
            app_network_access_type="PublicInternetOnly",
            vpc_id=vpc.vpc_id,
            subnet_ids=[s.subnet_id for s in vpc.public_subnets],
            default_user_settings=sagemaker.CfnDomain.UserSettingsProperty(
                execution_role=self.sm_role.role_arn,
                studio_web_portal="ENABLED",
                canvas_app_settings=sagemaker.CfnDomain.CanvasAppSettingsProperty(
                    workspace_settings=sagemaker.CfnDomain.WorkspaceSettingsProperty(
                        s3_artifact_path=f"s3://{self.bucket.bucket_name}/canvas/"),
                ),
            ),
        )
        domain.apply_removal_policy(cdk.RemovalPolicy.DESTROY)
        profile = sagemaker.CfnUserProfile(
            self, "UserProfile", domain_id=domain.attr_domain_id,
            user_profile_name="ml-engineer")
        profile.apply_removal_policy(cdk.RemovalPolicy.DESTROY)

        # -------------------------------------------------------------- outputs
        cdk.CfnOutput(self, "BucketName", value=self.bucket.bucket_name)
        cdk.CfnOutput(self, "SageMakerRoleArn", value=self.sm_role.role_arn)
        cdk.CfnOutput(self, "DomainId", value=domain.attr_domain_id)
        cdk.CfnOutput(self, "GlueDatabase", value=self.glue_db_name)
        cdk.CfnOutput(self, "RawDataS3Uri",
                      value=f"s3://{self.bucket.bucket_name}/raw/telco/telco_crm_export.csv")
        cdk.CfnOutput(self, "SeedStats", value=seed.get_att_string("Stats"))
