"""Delete the resources the lab creates OUTSIDE CloudFormation, so `cdk destroy` succeeds
and nothing keeps billing:
  * monitoring schedule, real-time endpoint + endpoint configs + models
  * SageMaker Studio / Canvas apps and spaces in the lab domain
  * model packages in the registry (the group itself is deleted by CloudFormation)
Run it before `cdk destroy --all`.
"""
import time

import boto3

sm = boto3.client("sagemaker")

try:
    sm.delete_monitoring_schedule(MonitoringScheduleName="nimbus-churn-data-quality")
    print("deleted monitoring schedule"); time.sleep(10)
except Exception as e:
    print("schedule:", str(e)[:80])

try:
    sm.delete_endpoint(EndpointName="nimbus-churn-endpoint"); print("deleted endpoint")
except Exception as e:
    print("endpoint:", str(e)[:80])

for cfg in sm.list_endpoint_configs(NameContains="nimbus-churn-cfg", MaxResults=100)["EndpointConfigs"]:
    sm.delete_endpoint_config(EndpointConfigName=cfg["EndpointConfigName"])
    print("deleted", cfg["EndpointConfigName"])
for m in sm.list_models(NameContains="nimbus-churn-v", MaxResults=100)["Models"]:
    sm.delete_model(ModelName=m["ModelName"]); print("deleted", m["ModelName"])

for pkg in sm.list_model_packages(ModelPackageGroupName="nimbus-churn-models",
                                  MaxResults=100)["ModelPackageSummaryList"]:
    sm.delete_model_package(ModelPackageName=pkg["ModelPackageArn"])
    print("deleted", pkg["ModelPackageArn"])

for d in sm.list_domains()["Domains"]:
    if d["DomainName"] != "nimbus-ml-lab":
        continue
    did = d["DomainId"]
    for app in sm.list_apps(DomainIdEquals=did)["Apps"]:
        if app["Status"] in ("Deleted", "Deleting"):
            continue
        kw = {"DomainId": did, "AppType": app["AppType"], "AppName": app["AppName"]}
        if "SpaceName" in app:
            kw["SpaceName"] = app["SpaceName"]
        else:
            kw["UserProfileName"] = app["UserProfileName"]
        sm.delete_app(**kw); print("deleting app", app["AppType"], app["AppName"])
    time.sleep(5)
    for sp in sm.list_spaces(DomainIdEquals=did)["Spaces"]:
        try:
            sm.delete_space(DomainId=did, SpaceName=sp["SpaceName"]); print("deleting space", sp["SpaceName"])
        except Exception as e:
            print("space (retry in a few minutes once apps are gone):", str(e)[:80])

print("\nDone. Wait until apps show 'Deleted' in the console, then run: cdk destroy --all")
print("Afterwards delete the domain's EFS volume (EFS console, tag ManagedByAmazonSageMakerResource).")
