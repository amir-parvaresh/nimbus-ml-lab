"""Chat with the Retention Copilot agent and see its reasoning trace.

  python3 invoke_agent.py "Customer 7590-VHVEG is calling about their bill. How risky are they and what can I offer?"
  python3 invoke_agent.py "Apply LOYAL12 for 7590-VHVEG, they agreed" --session demo1
  python3 invoke_agent.py "Which competitor is cheaper than us?"          # denied topic

Use the same --session to keep conversation memory between calls.
"""
import argparse
import json
import uuid

import boto3

from _lab import output

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("--session", default=str(uuid.uuid4()))
ap.add_argument("--quiet", action="store_true", help="hide the trace")
args = ap.parse_args()

rt = boto3.client("bedrock-agent-runtime")
resp = rt.invoke_agent(agentId=output("NimbusAgent", "AgentId"),
                       agentAliasId=output("NimbusAgent", "AgentAliasId"),
                       sessionId=args.session, inputText=args.text, enableTrace=True)

answer = ""
for event in resp["completion"]:
    if "chunk" in event:
        answer += event["chunk"]["bytes"].decode()
    elif "trace" in event and not args.quiet:
        t = event["trace"]["trace"]
        orch = t.get("orchestrationTrace", {})
        if "rationale" in orch:
            print("THINKING :", orch["rationale"]["text"][:300])
        inv = orch.get("invocationInput", {})
        if "actionGroupInvocationInput" in inv:
            a = inv["actionGroupInvocationInput"]
            print("TOOL CALL:", a.get("function"), {p["name"]: p["value"] for p in a.get("parameters", [])})
        if "knowledgeBaseLookupInput" in inv:
            print("KB SEARCH:", inv["knowledgeBaseLookupInput"]["text"])
        obs = orch.get("observation", {})
        if "actionGroupInvocationOutput" in obs:
            print("TOOL OUT :", obs["actionGroupInvocationOutput"]["text"][:300])
        if "guardrailTrace" in t:
            print("GUARDRAIL:", t["guardrailTrace"].get("action"))

print(f"\nSESSION {args.session}\nANSWER:\n{answer}")
