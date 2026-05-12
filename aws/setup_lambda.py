from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import boto3

from config.settings import AWS_ACCOUNT_ID, AWS_REGION, LAMBDA_FUNCTION_NAME, MODELS_LOCAL, S3_BUCKET, SNS_TOPIC_ARN

_LAMBDA_ROLE_NAME = "fintech-pipeline-lambda-role"
_LAMBDA_TIMEOUT   = 10    # segundos — velocity features pre-calculadas na Silver
_LAMBDA_MEMORY    = 512   # MB — suficiente para XGBoost + feature contract


def _get_or_create_lambda_role(iam) -> str:
    trust = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    }
    try:
        r = iam.create_role(
            RoleName=_LAMBDA_ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust),
            Description="Role para Lambda fintech-fraud-scorer",
        )
        role_arn = r["Role"]["Arn"]
        iam.attach_role_policy(RoleName=_LAMBDA_ROLE_NAME, PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole")
        iam.attach_role_policy(RoleName=_LAMBDA_ROLE_NAME, PolicyArn="arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess")
        iam.attach_role_policy(RoleName=_LAMBDA_ROLE_NAME, PolicyArn="arn:aws:iam::aws:policy/AmazonSNSFullAccess")
        import time; time.sleep(10)  # IAM propagation delay
        print(f"  Role criada: {role_arn}")
    except iam.exceptions.EntityAlreadyExistsException:
        role_arn = f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/{_LAMBDA_ROLE_NAME}"
        print(f"  Role ja existe: {role_arn}")
    return role_arn


def _zip_lambda() -> bytes:
    """Empacota lambda_scorer.py em um ZIP em memoria."""
    buf = io.BytesIO()
    lambda_src = Path(__file__).parent / "lambda_scorer.py"
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(lambda_src, "lambda_scorer.py")
    return buf.getvalue()


def upload_model_to_s3() -> None:
    """Sobe fraud_detector.json e feature_contract.json para s3://bucket/models/"""
    s3     = boto3.client("s3", region_name=AWS_REGION)
    models = Path(MODELS_LOCAL)

    for fname in ("fraud_detector.json", "feature_contract.json"):
        local = models / fname
        if not local.exists():
            print(f"  AVISO: {local} nao encontrado — execute ml/train.py primeiro")
            continue
        key = f"models/{fname}"
        s3.upload_file(str(local), S3_BUCKET.replace("s3a://","").replace("s3://",""), key)
        print(f"  Modelo enviado: s3://{S3_BUCKET}/{key}")


def deploy_lambda() -> str:
    """Cria ou atualiza a funcao Lambda. Retorna o ARN."""
    iam     = boto3.client("iam",    region_name=AWS_REGION)
    lam     = boto3.client("lambda", region_name=AWS_REGION)
    role_arn = _get_or_create_lambda_role(iam)
    bucket   = S3_BUCKET.replace("s3a://","").replace("s3://","")

    env_vars = {
        "S3_BUCKET":       bucket,
        "SNS_TOPIC_ARN":   SNS_TOPIC_ARN,
        "MODEL_S3_KEY":    "models/fraud_detector.json",
        "CONTRACT_S3_KEY": "models/feature_contract.json",
    }

    zip_bytes = _zip_lambda()

    try:
        resp = lam.create_function(
            FunctionName=  LAMBDA_FUNCTION_NAME,
            Runtime=       "python3.12",
            Role=          role_arn,
            Handler=       "lambda_scorer.lambda_handler",
            Code=          {"ZipFile": zip_bytes},
            Timeout=       _LAMBDA_TIMEOUT,
            MemorySize=    _LAMBDA_MEMORY,
            Environment=   {"Variables": env_vars},
            Description=   "Fintech real-time fraud scorer",
        )
        fn_arn = resp["FunctionArn"]
        print(f"  Lambda criada: {fn_arn}")
    except lam.exceptions.ResourceConflictException:
        lam.update_function_code(FunctionName=LAMBDA_FUNCTION_NAME, ZipFile=zip_bytes)
        lam.update_function_configuration(
            FunctionName=LAMBDA_FUNCTION_NAME,
            Timeout=_LAMBDA_TIMEOUT, MemorySize=_LAMBDA_MEMORY,
            Environment={"Variables": env_vars},
        )
        fn_arn = f"arn:aws:lambda:{AWS_REGION}:{AWS_ACCOUNT_ID}:function:{LAMBDA_FUNCTION_NAME}"
        print(f"  Lambda atualizada: {fn_arn}")

    return fn_arn


if __name__ == "__main__":
    print("\n[setup_lambda] Subindo modelo para S3...")
    upload_model_to_s3()
    print("\n[setup_lambda] Deployando Lambda...")
    arn = deploy_lambda()
    print(f"\n[setup_lambda] Concluido: {arn}\n")
