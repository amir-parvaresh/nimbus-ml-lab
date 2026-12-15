#!/usr/bin/env python3
"""Nimbus Telecom ML lab - CDK app.

Five independent-but-chained stacks. Deploy them one at a time as you work
through the lab (see README.md):

  cdk deploy NimbusFoundation   # S3 data lake, seed data, Glue catalog, SageMaker domain (Canvas / Data Wrangler)
  cdk deploy NimbusDataPrep     # DataBrew, Glue Data Quality, Athena, Feature Store
  cdk deploy NimbusMLOps        # SageMaker Pipeline, Model Registry, approval -> auto-deploy, drift alarm
  cdk deploy NimbusRag          # Bedrock Knowledge Base on S3 Vectors, Guardrail, Prompt Management
  cdk deploy NimbusAgent        # Bedrock Agent ("retention copilot") with action group + KB
"""
import aws_cdk as cdk

from stacks.config import LabConfig
from stacks.foundation_stack import FoundationStack
from stacks.dataprep_stack import DataPrepStack
from stacks.mlops_stack import MLOpsStack
from stacks.rag_stack import RagStack
from stacks.agent_stack import AgentStack

app = cdk.App()
cfg = LabConfig.from_app(app)
env = cdk.Environment(account=cfg.account, region=cfg.region)

foundation = FoundationStack(app, "NimbusFoundation", cfg=cfg, env=env)

dataprep = DataPrepStack(app, "NimbusDataPrep", cfg=cfg, foundation=foundation, env=env)

mlops = MLOpsStack(app, "NimbusMLOps", cfg=cfg, foundation=foundation, env=env)

rag = RagStack(app, "NimbusRag", cfg=cfg, foundation=foundation, env=env)

AgentStack(app, "NimbusAgent", cfg=cfg, foundation=foundation, dataprep=dataprep,
           rag=rag, env=env)

cdk.Tags.of(app).add("project", "nimbus-ml-lab")
app.synth()
