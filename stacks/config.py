"""Shared lab configuration (names, model IDs, region-specific image URIs)."""
import os
from dataclasses import dataclass

import aws_cdk as cdk

# AWS-owned ECR registries for SageMaker prebuilt images.
# Only these regions are wired up; the lab is written and tested for us-east-1.
IMAGE_REGISTRY = {
    "us-east-1": {"framework": "683313688378", "model_monitor": "156813124566"},
    "us-west-2": {"framework": "246618743249", "model_monitor": "159807026194"},
    "eu-central-1": {"framework": "492215442770", "model_monitor": "048819808253"},
}

ENDPOINT_NAME = "nimbus-churn-endpoint"
MODEL_PACKAGE_GROUP = "nimbus-churn-models"
FEATURE_GROUP = "nimbus-customers"
PIPELINE_NAME = "nimbus-churn-pipeline"


@dataclass
class LabConfig:
    account: str
    region: str
    prefix: str
    agent_model_id: str
    rag_model_id: str
    embedding_model_id: str
    chunking: str
    endpoint_instance_type: str

    @staticmethod
    def from_app(app: cdk.App) -> "LabConfig":
        region = os.environ.get("CDK_DEFAULT_REGION", "us-east-1")
        if region not in IMAGE_REGISTRY:
            raise ValueError(
                f"Region {region} is not wired up in stacks/config.py IMAGE_REGISTRY. "
                "Use us-east-1 (recommended) or us-west-2, or add the registry IDs for your region.")
        ctx = app.node.try_get_context
        geo = "us" if region.startswith("us-") else "eu"
        return LabConfig(
            account=os.environ.get("CDK_DEFAULT_ACCOUNT", ""),
            region=region,
            prefix=ctx("prefix") or "nimbus",
            agent_model_id=ctx("agentModelId") or f"{geo}.amazon.nova-pro-v1:0",
            rag_model_id=ctx("ragModelId") or f"{geo}.amazon.nova-lite-v1:0",
            embedding_model_id=ctx("embeddingModelId") or "amazon.titan-embed-text-v2:0",
            chunking=(ctx("chunking") or "hierarchical").lower(),
            endpoint_instance_type=ctx("endpointInstanceType") or "ml.m5.large",
        )

    # ---- image URIs -------------------------------------------------------
    def sklearn_image(self) -> str:
        acct = IMAGE_REGISTRY[self.region]["framework"]
        return f"{acct}.dkr.ecr.{self.region}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"

    def xgboost_image(self) -> str:
        acct = IMAGE_REGISTRY[self.region]["framework"]
        return f"{acct}.dkr.ecr.{self.region}.amazonaws.com/sagemaker-xgboost:1.7-1"

    def model_monitor_image(self) -> str:
        acct = IMAGE_REGISTRY[self.region]["model_monitor"]
        return f"{acct}.dkr.ecr.{self.region}.amazonaws.com/sagemaker-model-monitor-analyzer"

    # ---- Bedrock ARNs -----------------------------------------------------
    def inference_profile_arn(self, model_id: str) -> str:
        return f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/{model_id}"

    def foundation_model_arn(self, model_id: str) -> str:
        return f"arn:aws:bedrock:{self.region}::foundation-model/{model_id}"
