"""Stack 4 - RAG on Amazon Bedrock.

* Amazon S3 Vectors vector bucket + index (Titan Text Embeddings V2, 1024 dims)
* Bedrock Knowledge Base over s3://BUCKET/knowledge/ (Nimbus policy docs + metadata files)
  Chunking strategy selectable: -c chunking=fixed|hierarchical|semantic|none
* Auto-refresh: new/changed doc in knowledge/ -> EventBridge -> Lambda -> StartIngestionJob
* Bedrock Guardrail: PII masking, denied topics, prompt-attack filter, contextual grounding
* Bedrock Prompt Management: versioned retention-email prompt with two variants
"""
import os

import aws_cdk as cdk
from aws_cdk import (
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_lambda as _lambda,
)
from constructs import Construct

from .config import LabConfig
from .foundation_stack import FoundationStack

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cfn(scope, cid, rtype, props):
    return cdk.CfnResource(scope, cid, type=rtype, properties=props)


def chunking_config(strategy: str) -> dict:
    if strategy == "fixed":
        return {"ChunkingStrategy": "FIXED_SIZE",
                "FixedSizeChunkingConfiguration": {"MaxTokens": 300, "OverlapPercentage": 20}}
    if strategy == "semantic":
        return {"ChunkingStrategy": "SEMANTIC",
                "SemanticChunkingConfiguration": {"MaxTokens": 300, "BufferSize": 1,
                                                  "BreakpointPercentileThreshold": 90}}
    if strategy == "none":
        return {"ChunkingStrategy": "NONE"}
    # hierarchical: retrieve on small child chunks, return the bigger parent for context
    return {"ChunkingStrategy": "HIERARCHICAL",
            "HierarchicalChunkingConfiguration": {
                "LevelConfigurations": [{"MaxTokens": 1000}, {"MaxTokens": 250}],
                "OverlapTokens": 50}}


class RagStack(cdk.Stack):
    def __init__(self, scope: Construct, cid: str, *, cfg: LabConfig,
                 foundation: FoundationStack, **kw) -> None:
        super().__init__(scope, cid, **kw)
        p, bucket = cfg.prefix, foundation.bucket
        vb_name = f"{p}-vectors-{self.account}"
        index_name = "nimbus-policies"

        # ---------------------------------------------------------- S3 Vectors
        vector_bucket = cfn(self, "VectorBucket", "AWS::S3Vectors::VectorBucket",
                            {"VectorBucketName": vb_name})
        index = cfn(self, "VectorIndex", "AWS::S3Vectors::Index", {
            "VectorBucketName": vb_name,
            "IndexName": index_name,
            "DataType": "float32",
            "Dimension": 1024,
            "DistanceMetric": "cosine",
            # Bedrock stores chunk text + its own metadata in these keys; they must be
            # non-filterable (filterable metadata is limited to 2 KB per vector)
            "MetadataConfiguration": {"NonFilterableMetadataKeys": [
                "AMAZON_BEDROCK_TEXT", "AMAZON_BEDROCK_METADATA"]},
        })
        index.add_dependency(vector_bucket)
        vector_bucket_arn = f"arn:aws:s3vectors:{self.region}:{self.account}:bucket/{vb_name}"

        # -------------------------------------------------------- KB service role
        embed_arn = cfg.foundation_model_arn(cfg.embedding_model_id)
        kb_role = iam.Role(self, "KbRole", role_name=f"{p}-bedrock-kb-role",
                           assumed_by=iam.ServicePrincipal(
                               "bedrock.amazonaws.com",
                               conditions={"StringEquals": {"aws:SourceAccount": self.account}}))
        kb_role.add_to_policy(iam.PolicyStatement(actions=["bedrock:InvokeModel"],
                                                  resources=[embed_arn]))
        kb_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[bucket.bucket_arn, f"{bucket.bucket_arn}/knowledge/*"]))
        kb_role.add_to_policy(iam.PolicyStatement(
            actions=["s3vectors:PutVectors", "s3vectors:GetVectors", "s3vectors:DeleteVectors",
                     "s3vectors:QueryVectors", "s3vectors:GetIndex", "s3vectors:ListVectors"],
            resources=[vector_bucket_arn, f"{vector_bucket_arn}/index/*"]))

        # ------------------------------------------------------- Knowledge Base
        kb = cfn(self, "KnowledgeBase", "AWS::Bedrock::KnowledgeBase", {
            "Name": f"{p}-policies-kb",
            "Description": "Nimbus Telecom plans, policies, retention playbook and support guides",
            "RoleArn": kb_role.role_arn,
            "KnowledgeBaseConfiguration": {
                "Type": "VECTOR",
                "VectorKnowledgeBaseConfiguration": {
                    "EmbeddingModelArn": embed_arn,
                    "EmbeddingModelConfiguration": {"BedrockEmbeddingModelConfiguration": {
                        "Dimensions": 1024, "EmbeddingDataType": "FLOAT32"}},
                },
            },
            "StorageConfiguration": {
                "Type": "S3_VECTORS",
                "S3VectorsConfiguration": {"IndexArn": index.ref},
            },
        })
        kb.node.add_dependency(kb_role)
        self.kb_id = kb.get_att("KnowledgeBaseId").to_string()
        self.kb_arn = kb.get_att("KnowledgeBaseArn").to_string()

        ds = cfn(self, "DataSource", "AWS::Bedrock::DataSource", {
            "KnowledgeBaseId": self.kb_id,
            "Name": f"nimbus-docs-{cfg.chunking}",
            "Description": f"S3 knowledge/ prefix, {cfg.chunking} chunking",
            "DataDeletionPolicy": "DELETE",
            "DataSourceConfiguration": {
                "Type": "S3",
                "S3Configuration": {"BucketArn": bucket.bucket_arn,
                                    "InclusionPrefixes": ["knowledge/"]},
            },
            "VectorIngestionConfiguration": {"ChunkingConfiguration": chunking_config(cfg.chunking)},
        })
        self.ds_id = ds.get_att("DataSourceId").to_string()

        # --------------------------------------- auto-sync on new/changed docs
        sync_fn = _lambda.Function(
            self, "KbSyncFn", function_name=f"{p}-kb-sync",
            runtime=_lambda.Runtime.PYTHON_3_12, handler="index.handler",
            code=_lambda.Code.from_asset(os.path.join(ROOT, "lambda", "kb_sync")),
            timeout=cdk.Duration.seconds(30),
            environment={"KB_ID": self.kb_id, "DS_ID": self.ds_id})
        sync_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock:StartIngestionJob"], resources=[self.kb_arn]))
        events.Rule(
            self, "KnowledgeChanged",
            event_pattern=events.EventPattern(
                source=["aws.s3"], detail_type=["Object Created", "Object Deleted"],
                detail={"bucket": {"name": [bucket.bucket_name]},
                        "object": {"key": [{"prefix": "knowledge/"}]}}),
            targets=[targets.LambdaFunction(sync_fn)])

        # ------------------------------------------------------------ Guardrail
        guardrail = cfn(self, "Guardrail", "AWS::Bedrock::Guardrail", {
            "Name": f"{p}-customer-safety",
            "Description": "Safety + compliance policy for Nimbus customer-facing GenAI",
            "BlockedInputMessaging": "Sorry, I can't help with that request. "
                                     "Please contact a Nimbus specialist.",
            "BlockedOutputsMessaging": "Sorry, I can't share that. "
                                       "Please contact a Nimbus specialist.",
            "ContentPolicyConfig": {"FiltersConfig": [
                {"Type": t, "InputStrength": "HIGH", "OutputStrength": "HIGH"}
                for t in ["HATE", "INSULTS", "SEXUAL", "VIOLENCE", "MISCONDUCT"]
            ] + [{"Type": "PROMPT_ATTACK", "InputStrength": "HIGH", "OutputStrength": "NONE"}]},
            "TopicPolicyConfig": {"TopicsConfig": [
                {"Name": "CompetitorRecommendations", "Type": "DENY",
                 "Definition": "Recommending, comparing in detail, or helping a customer switch "
                               "to another telecom provider or a competitor's plans.",
                 "Examples": ["Which competitor has a cheaper fiber plan than Nimbus?",
                              "Help me port my number to another carrier."]},
                {"Name": "LegalAdvice", "Type": "DENY",
                 "Definition": "Giving legal advice or opinions about suing, contract law "
                               "disputes or regulatory complaints.",
                 "Examples": ["Can I sue Nimbus for the outage?",
                              "Is my contract legally enforceable?"]},
            ]},
            "SensitiveInformationPolicyConfig": {"PiiEntitiesConfig": [
                {"Type": "EMAIL", "Action": "ANONYMIZE"},
                {"Type": "PHONE", "Action": "ANONYMIZE"},
                {"Type": "NAME", "Action": "ANONYMIZE"},
                {"Type": "CREDIT_DEBIT_CARD_NUMBER", "Action": "BLOCK"},
                {"Type": "US_BANK_ACCOUNT_NUMBER", "Action": "BLOCK"},
            ]},
            "WordPolicyConfig": {"ManagedWordListsConfig": [{"Type": "PROFANITY"}]},
            "ContextualGroundingPolicyConfig": {"FiltersConfig": [
                {"Type": "GROUNDING", "Threshold": 0.7},
                {"Type": "RELEVANCE", "Threshold": 0.5},
            ]},
        })
        guardrail_version = cfn(self, "GuardrailVersion", "AWS::Bedrock::GuardrailVersion", {
            "GuardrailIdentifier": guardrail.get_att("GuardrailId").to_string(),
            "Description": "v1 - initial policy"})
        self.guardrail_id = guardrail.get_att("GuardrailId").to_string()
        self.guardrail_arn = guardrail.get_att("GuardrailArn").to_string()
        self.guardrail_version = guardrail_version.get_att("Version").to_string()

        # ----------------------------------------------------- Prompt Management
        template = (
            "You are a retention specialist at Nimbus Telecom.\n"
            "Write a short email to customer {{customer_name}} who is at {{risk_level}} risk of "
            "cancelling. Their situation: {{situation}}.\n"
            "Offer exactly this retention offer: {{offer}}.\n"
            "Do not invent prices or offers. Sign as 'The Nimbus Care Team'.")
        variables = [{"Name": v} for v in ["customer_name", "risk_level", "situation", "offer"]]

        def variant(name, temperature, max_tokens, style):
            return {"Name": name, "TemplateType": "TEXT", "ModelId": cfg.rag_model_id,
                    "TemplateConfiguration": {"Text": {"Text": template + f"\nStyle: {style}",
                                                       "InputVariables": variables}},
                    "InferenceConfiguration": {"Text": {"Temperature": temperature,
                                                        "TopP": 0.9, "MaxTokens": max_tokens}}}

        prompt = cfn(self, "RetentionPrompt", "AWS::Bedrock::Prompt", {
            "Name": f"{p}-retention-email",
            "Description": "Retention email generator - compare variants in the console",
            "DefaultVariant": "warm",
            "Variants": [variant("warm", 0.7, 400, "warm, empathetic, under 150 words"),
                         variant("concise", 0.2, 200, "factual, bullet points, under 80 words")],
        })
        cfn(self, "RetentionPromptV1", "AWS::Bedrock::PromptVersion", {
            "PromptArn": prompt.get_att("Arn").to_string(), "Description": "v1"})

        cdk.CfnOutput(self, "KnowledgeBaseId", value=self.kb_id)
        cdk.CfnOutput(self, "DataSourceId", value=self.ds_id)
        cdk.CfnOutput(self, "GuardrailId", value=self.guardrail_id)
        cdk.CfnOutput(self, "GuardrailVersionOut", value=self.guardrail_version)
        cdk.CfnOutput(self, "VectorBucketName", value=vb_name)
        cdk.CfnOutput(self, "RagModelArn", value=cfg.inference_profile_arn(cfg.rag_model_id))
