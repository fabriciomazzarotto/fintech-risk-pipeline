"""
Setup completo da infraestrutura AWS para o Fintech Risk Pipeline.
Cria: S3, IAM roles, Glue jobs, Step Functions, SNS, Crawlers, Lambda.
Executar uma vez por ambiente.
"""
from __future__ import annotations

import json
import sys

import boto3

from config.settings import (
    AWS_ACCOUNT_ID, AWS_REGION, GLUE_DATABASE, GLUE_ROLE, LAMBDA_FUNCTION_NAME,
    S3_BUCKET, SFN_ROLE, SFN_NAME, SNS_TOPIC_ARN,
)

_BUCKET = S3_BUCKET.replace("s3a://", "").replace("s3://", "")

# Nomes dos Glue jobs
GLUE_JOBS = {
    "bronze":  "fintech-bronze-job",
    "silver":  "fintech-silver-job",
    "gold":    "fintech-gold-job",
    "diamond": "fintech-diamond-job",
}

# S3 key dos scripts (subidos pelo usuario antes do setup)
SCRIPT_PREFIX = f"s3://{_BUCKET}/scripts"


def _step(n: int, title: str) -> None:
    print(f"\n[{n}] {title}")
    print("─" * 50)


# ─── S3 ──────────────────────────────────────────────────────────────────────

def create_s3_bucket() -> None:
    s3 = boto3.client("s3", region_name=AWS_REGION)
    try:
        if AWS_REGION == "us-east-1":
            s3.create_bucket(Bucket=_BUCKET)
        else:
            s3.create_bucket(Bucket=_BUCKET, CreateBucketConfiguration={"LocationConstraint": AWS_REGION})
        s3.put_bucket_versioning(Bucket=_BUCKET, VersioningConfiguration={"Status": "Enabled"})
        for prefix in ("raw/", "bronze/", "silver/", "gold/", "diamond/", "models/", "scripts/", "logs/"):
            s3.put_object(Bucket=_BUCKET, Key=prefix)
        print(f"  Bucket criado: s3://{_BUCKET}")
    except s3.exceptions.BucketAlreadyOwnedByYou:
        print(f"  Bucket ja existe: s3://{_BUCKET}")


# ─── IAM Roles ────────────────────────────────────────────────────────────────

def _create_role(iam, name: str, service: str, policies: list[str]) -> str:
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": service}, "Action": "sts:AssumeRole"}]}
    try:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        for p in policies:
            iam.attach_role_policy(RoleName=name, PolicyArn=p)
        print(f"  Role criada: {name}")
    except iam.exceptions.EntityAlreadyExistsException:
        arn = f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/{name}"
        print(f"  Role ja existe: {name}")
    return arn


def create_iam_roles() -> tuple[str, str]:
    iam = boto3.client("iam", region_name=AWS_REGION)
    glue_arn = _create_role(iam, GLUE_ROLE, "glue.amazonaws.com", [
        "arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole",
        "arn:aws:iam::aws:policy/AmazonS3FullAccess",
        "arn:aws:iam::aws:policy/CloudWatchFullAccess",
    ])
    sfn_arn = _create_role(iam, SFN_ROLE, "states.amazonaws.com", [
        "arn:aws:iam::aws:policy/AWSStepFunctionsFullAccess",
        "arn:aws:iam::aws:policy/AWSGlueConsoleFullAccess",
    ])
    return glue_arn, sfn_arn


# ─── Glue Jobs ────────────────────────────────────────────────────────────────

def create_glue_jobs(glue_role_arn: str) -> None:
    glue = boto3.client("glue", region_name=AWS_REGION)
    for layer, job_name in GLUE_JOBS.items():
        try:
            glue.create_job(
                Name=        job_name,
                Role=        glue_role_arn,
                Command={
                    "Name":           "glueetl",
                    "ScriptLocation": f"{SCRIPT_PREFIX}/glue_{layer}.py",
                    "PythonVersion":  "3",
                },
                DefaultArguments={
                    "--S3_BUCKET":             _BUCKET,
                    "--job-language":          "python",
                    "--datalake-formats":      "delta",          # ativa Delta automaticamente
                    "--enable-job-insights":   "true",
                    "--enable-auto-scaling":   "true",
                    "--TempDir":               f"s3://{_BUCKET}/logs/glue-temp/",
                    "--enable-metrics":        "",
                    # SEM --conf: getResolvedOptions nao aceita --conf combinado
                },
                GlueVersion=     "4.0",
                WorkerType=      "G.1X",
                NumberOfWorkers= 2,
                Timeout=         60,  # minutos
                Description=     f"Fintech Risk Pipeline — {layer.capitalize()} layer",
            )
            print(f"  [OK] {job_name}")
        except glue.exceptions.AlreadyExistsException:
            print(f"  [--] {job_name} ja existe")


# ─── SNS ─────────────────────────────────────────────────────────────────────

def create_sns_topic() -> str:
    sns = boto3.client("sns", region_name=AWS_REGION)
    resp = sns.create_topic(Name="fintech-alerts")
    arn  = resp["TopicArn"]
    sns.subscribe(TopicArn=arn, Protocol="email", Endpoint="robson@wisedatatech.com.br")
    print(f"  SNS topic: {arn}")
    return arn


# ─── Step Functions ───────────────────────────────────────────────────────────

def create_step_functions(sfn_role_arn: str) -> str:
    sfn = boto3.client("stepfunctions", region_name=AWS_REGION)

    def _glue_task(job_name: str, next_state: str | None) -> dict:
        state = {
            "Type": "Task",
            "Resource": "arn:aws:states:::glue:startJobRun.sync",
            "Parameters": {
                "JobName": job_name,
                "Arguments": {"--S3_BUCKET": _BUCKET},
            },
            "Retry": [{"ErrorEquals": ["States.ALL"], "MaxAttempts": 1, "IntervalSeconds": 60}],
            "Catch": [{"ErrorEquals": ["States.ALL"], "Next": "NotifyFailure"}],
        }
        if next_state:
            state["Next"] = next_state
        else:
            state["End"] = True
        return state

    definition = {
        "Comment": "Fintech Risk Pipeline: Bronze -> Silver -> Gold -> Diamond + ML",
        "StartAt": "Bronze",
        "States": {
            "Bronze":  _glue_task(GLUE_JOBS["bronze"],  "Silver"),
            "Silver":  _glue_task(GLUE_JOBS["silver"],  "Gold"),
            "Gold":    _glue_task(GLUE_JOBS["gold"],    "Diamond"),
            "Diamond": _glue_task(GLUE_JOBS["diamond"], None),
            "NotifyFailure": {
                "Type": "Task",
                "Resource": "arn:aws:states:::sns:publish",
                "Parameters": {
                    "TopicArn": SNS_TOPIC_ARN,
                    "Message.$": "States.Format('Pipeline falhou na etapa: {}', $$.State.Name)",
                    "Subject": "FintechPipeline — FALHA",
                },
                "End": True,
            },
        },
    }

    try:
        resp = sfn.create_state_machine(
            name=       SFN_NAME,
            definition= json.dumps(definition),
            roleArn=    sfn_role_arn,
            type=       "STANDARD",
        )
        print(f"  Step Functions: {resp['stateMachineArn']}")
        return resp["stateMachineArn"]
    except sfn.exceptions.StateMachineAlreadyExists:
        arn = f"arn:aws:states:{AWS_REGION}:{AWS_ACCOUNT_ID}:stateMachine:{SFN_NAME}"
        print(f"  Step Functions ja existe: {arn}")
        return arn


# ─── Main ─────────────────────────────────────────────────────────────────────

def setup_all() -> None:
    print(f"\n{'═'*60}")
    print(f"  FINTECH AWS SETUP  [account={AWS_ACCOUNT_ID}  region={AWS_REGION}]")
    print(f"{'═'*60}")

    _step(1, "S3 bucket")
    create_s3_bucket()

    _step(2, "IAM Roles (Glue + Step Functions)")
    glue_arn, sfn_arn = create_iam_roles()

    _step(3, "Glue Jobs (Bronze / Silver / Gold / Diamond)")
    create_glue_jobs(glue_arn)

    _step(4, "SNS Topic (alertas)")
    create_sns_topic()

    _step(5, "Step Functions (orchestracao diaria)")
    create_step_functions(sfn_arn)

    _step(6, "Glue Crawlers (catalogo para Athena)")
    from aws.setup_crawler import create_crawlers
    create_crawlers()

    _step(7, "Lambda Scorer + modelo")
    from aws.setup_lambda import deploy_lambda, upload_model_to_s3
    upload_model_to_s3()
    deploy_lambda()

    print(f"\n{'═'*60}")
    print(f"  SETUP CONCLUIDO")
    print(f"  S3      : s3://{_BUCKET}")
    print(f"  Glue DB : {GLUE_DATABASE}")
    print(f"  SFN     : {SFN_NAME}")
    print(f"  Lambda  : {LAMBDA_FUNCTION_NAME}")
    print(f"\n  Proximo passo: subir scripts Glue para s3://{_BUCKET}/scripts/")
    print(f"  aws s3 cp aws/glue_bronze.py  s3://{_BUCKET}/scripts/glue_bronze.py")
    print(f"  aws s3 cp aws/glue_silver.py  s3://{_BUCKET}/scripts/glue_silver.py")
    print(f"  aws s3 cp aws/glue_gold.py    s3://{_BUCKET}/scripts/glue_gold.py")
    print(f"  aws s3 cp aws/glue_diamond.py s3://{_BUCKET}/scripts/glue_diamond.py")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    setup_all()
