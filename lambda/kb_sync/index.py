"""Start a Knowledge Base ingestion (sync) job when a document under knowledge/ changes.

Several uploads at once trigger several events; only one ingestion job can run per data
source, so a ConflictException just means a sync is already in progress (it will pick
up the new files) - safe to ignore.
"""
import os

import boto3

agent = boto3.client("bedrock-agent")


def handler(event, _ctx):
    key = event.get("detail", {}).get("object", {}).get("key", "?")
    try:
        job = agent.start_ingestion_job(knowledgeBaseId=os.environ["KB_ID"],
                                        dataSourceId=os.environ["DS_ID"],
                                        description=f"auto-sync after change to {key}")
        print("Started", job["ingestionJob"]["ingestionJobId"], "for", key)
    except agent.exceptions.ConflictException:
        print("Ingestion already running - skipping for", key)
