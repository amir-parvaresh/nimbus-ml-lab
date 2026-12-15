"""Stack 5 - Agentic AI: the Nimbus "Retention Copilot".

A Bedrock Agent used by call-centre staff. It can:
  * look up a customer profile in the Feature Store online store
  * score churn risk with the SageMaker endpoint (falls back to a heuristic if it's offline)
  * search the policies Knowledge Base for eligible retention offers
  * record a retention offer in DynamoDB (business rules enforced in the Lambda)
All inputs/outputs pass through the Guardrail from the RAG stack.
"""
import os

import aws_cdk as cdk
from aws_cdk import (
    aws_dynamodb as ddb,
    aws_iam as iam,
    aws_lambda as _lambda,
)
from constructs import Construct

from .config import ENDPOINT_NAME, LabConfig
from .dataprep_stack import DataPrepStack
from .foundation_stack import FoundationStack
from .rag_stack import RagStack

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INSTRUCTION = """You are the Nimbus Telecom Retention Copilot, assisting call-centre agents.
For any question about a specific customer:
1. Call get_customer_profile, then predict_churn_risk for that customer.
2. Search the knowledge base for the retention offers playbook and pick ONLY offers the
   customer is eligible for. Explain the eligibility rule you applied and cite the policy.
3. Only call create_retention_offer when the human agent explicitly asks you to apply an offer.
Never invent offers, prices or discounts that are not in the knowledge base.
Be concise: use short bullet points. Refer to customers by customer ID only."""


def cfn(scope, cid, rtype, props):
    return cdk.CfnResource(scope, cid, type=rtype, properties=props)


def param(desc, required=True, ptype="string"):
    return {"Type": ptype, "Description": desc, "Required": required}


class AgentStack(cdk.Stack):
    def __init__(self, scope: Construct, cid: str, *, cfg: LabConfig,
                 foundation: FoundationStack, dataprep: DataPrepStack, rag: RagStack,
                 **kw) -> None:
        super().__init__(scope, cid, **kw)
        p, bucket = cfg.prefix, foundation.bucket

        offers = ddb.Table(
            self, "Offers", table_name=f"{p}-retention-offers",
            partition_key=ddb.Attribute(name="customer_id", type=ddb.AttributeType.STRING),
            sort_key=ddb.Attribute(name="created_at", type=ddb.AttributeType.STRING),
            billing_mode=ddb.BillingMode.PAY_PER_REQUEST,
            removal_policy=cdk.RemovalPolicy.DESTROY)

        fn = _lambda.Function(
            self, "ActionsFn", function_name=f"{p}-agent-actions",
            runtime=_lambda.Runtime.PYTHON_3_12, handler="index.handler",
            code=_lambda.Code.from_asset(os.path.join(ROOT, "lambda", "agent_actions")),
            timeout=cdk.Duration.seconds(30), memory_size=256,
            environment={
                "FEATURE_GROUP": dataprep.feature_group_name,
                "ENDPOINT_NAME": ENDPOINT_NAME,
                "OFFERS_TABLE": offers.table_name,
                "BUCKET": bucket.bucket_name,
                "SPEC_KEY": "pipeline/artifacts/feature_spec.json",
            })
        offers.grant_read_write_data(fn)
        bucket.grant_read(fn, "pipeline/artifacts/*")
        fn.add_to_role_policy(iam.PolicyStatement(
            actions=["sagemaker:GetRecord"],
            resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:feature-group/{dataprep.feature_group_name}"]))
        fn.add_to_role_policy(iam.PolicyStatement(
            actions=["sagemaker:InvokeEndpoint"],
            resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/{ENDPOINT_NAME}"]))

        # ------------------------------------------------------ agent role
        agent_role = iam.Role(
            self, "AgentRole", role_name=f"AmazonBedrockExecutionRoleForAgents_{p}",
            assumed_by=iam.ServicePrincipal(
                "bedrock.amazonaws.com",
                conditions={"StringEquals": {"aws:SourceAccount": self.account}}))
        agent_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream",
                     "bedrock:GetInferenceProfile", "bedrock:GetFoundationModel"],
            resources=["arn:aws:bedrock:*::foundation-model/*",
                       f"arn:aws:bedrock:*:{self.account}:inference-profile/*"]))
        agent_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:Retrieve"], resources=[rag.kb_arn]))
        agent_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:ApplyGuardrail"], resources=[rag.guardrail_arn]))

        functions = [
            {"Name": "get_customer_profile",
             "Description": "Get a customer's contract, services, tenure and charges by customer ID.",
             "Parameters": {"customer_id": param("Customer ID, e.g. 7590-VHVEG")}},
            {"Name": "predict_churn_risk",
             "Description": "Predict the probability (0-1) that the customer cancels, with a risk band.",
             "Parameters": {"customer_id": param("Customer ID, e.g. 7590-VHVEG")}},
            {"Name": "create_retention_offer",
             "Description": "Record a retention offer for a customer. Only when the human agent asks.",
             "Parameters": {
                 "customer_id": param("Customer ID"),
                 "offer_code": param("Offer code from the retention playbook, e.g. LOYAL12"),
                 "notes": param("Short justification", required=False)}},
        ]

        agent = cfn(self, "Agent", "AWS::Bedrock::Agent", {
            "AgentName": f"{p}-retention-copilot",
            "Description": "Helps call-centre staff keep customers who are likely to cancel",
            "AgentResourceRoleArn": agent_role.role_arn,
            "FoundationModel": cfg.agent_model_id,
            "Instruction": INSTRUCTION,
            "IdleSessionTTLInSeconds": 900,
            "AutoPrepare": True,
            "ActionGroups": [{
                "ActionGroupName": "customer-tools",
                "Description": "Customer profile, churn scoring and offer booking",
                "ActionGroupExecutor": {"Lambda": fn.function_arn},
                "ActionGroupState": "ENABLED",
                "FunctionSchema": {"Functions": functions},
            }],
            "KnowledgeBases": [{
                "KnowledgeBaseId": rag.kb_id,
                "Description": "Nimbus plans, contracts, retention offers playbook, billing FAQ "
                               "and fiber troubleshooting guide. Use it for any policy question.",
                "KnowledgeBaseState": "ENABLED",
            }],
            "GuardrailConfiguration": {"GuardrailIdentifier": rag.guardrail_id,
                                       "GuardrailVersion": rag.guardrail_version},
        })
        agent.node.add_dependency(agent_role)

        fn.add_permission("AllowBedrockAgent",
                          principal=iam.ServicePrincipal("bedrock.amazonaws.com"),
                          source_arn=agent.get_att("AgentArn").to_string())

        alias = cfn(self, "AgentAlias", "AWS::Bedrock::AgentAlias", {
            "AgentId": agent.get_att("AgentId").to_string(),
            "AgentAliasName": "live",
            "Description": "Alias used by the call-centre app"})

        cdk.CfnOutput(self, "AgentId", value=agent.get_att("AgentId").to_string())
        cdk.CfnOutput(self, "AgentAliasId", value=alias.get_att("AgentAliasId").to_string())
        cdk.CfnOutput(self, "OffersTable", value=offers.table_name)
