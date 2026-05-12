from __future__ import annotations

from datetime import datetime, timezone

import boto3

from config.settings import AWS_REGION, SNS_TOPIC_ARN

_NAMESPACE = "FintechPipeline"

# ─── Definicoes de alarmes ────────────────────────────────────────────────────
# threshold, comparison_operator, periodo (segundos), evaluation_periods

_ALARMS: list[dict] = [
    {
        "AlarmName":          "FintechPipeline-FraudRateCritical",
        "MetricName":         "FraudRate",
        "Threshold":          0.05,
        "ComparisonOperator": "GreaterThanThreshold",
        "EvaluationPeriods":  1,
        "Period":             3600,
        "Statistic":          "Average",
        "AlarmDescription":   "Fraud rate > 5% — nivel critico, acionar time antifraude imediatamente",
        "Dimensions":         [{"Name": "Layer", "Value": "Silver"}],
    },
    {
        "AlarmName":          "FintechPipeline-FraudRateHigh",
        "MetricName":         "FraudRate",
        "Threshold":          0.03,
        "ComparisonOperator": "GreaterThanThreshold",
        "EvaluationPeriods":  2,
        "Period":             3600,
        "Statistic":          "Average",
        "AlarmDescription":   "Fraud rate > 3% por 2 horas — alerta alto",
        "Dimensions":         [{"Name": "Layer", "Value": "Silver"}],
    },
    {
        "AlarmName":          "FintechPipeline-SilverRejectionHigh",
        "MetricName":         "RejectionRate",
        "Threshold":          0.25,
        "ComparisonOperator": "GreaterThanThreshold",
        "EvaluationPeriods":  1,
        "Period":             3600,
        "Statistic":          "Average",
        "AlarmDescription":   "Taxa de rejeicao Silver > 25% — possivel corrupcao de dados ou mudanca de schema",
        "Dimensions":         [{"Name": "Layer", "Value": "Silver"}],
    },
    {
        "AlarmName":          "FintechPipeline-DefaultRateHigh",
        "MetricName":         "DefaultRate",
        "Threshold":          0.10,
        "ComparisonOperator": "GreaterThanThreshold",
        "EvaluationPeriods":  1,
        "Period":             86400,   # diario
        "Statistic":          "Average",
        "AlarmDescription":   "Taxa de inadimplencia > 10% — acionar risk management",
        "Dimensions":         [{"Name": "Layer", "Value": "Gold"}],
    },
    {
        "AlarmName":          "FintechPipeline-MLPredictionRateAnomaly",
        "MetricName":         "MLFraudPredictionRate",
        "Threshold":          0.10,
        "ComparisonOperator": "GreaterThanThreshold",
        "EvaluationPeriods":  3,
        "Period":             3600,
        "Statistic":          "Average",
        "AlarmDescription":   "Modelo ML prevendo > 10% de fraudes — possivel drift ou degradacao",
        "Dimensions":         [{"Name": "Model", "Value": "fraud_detector"}],
    },
    {
        "AlarmName":          "FintechPipeline-GlueJobFailure",
        "MetricName":         "glue.driver.aggregate.numFailedTasks",
        "Namespace":          "Glue",   # namespace diferente — sobrescreve _NAMESPACE
        "Threshold":          1,
        "ComparisonOperator": "GreaterThanOrEqualToThreshold",
        "EvaluationPeriods":  1,
        "Period":             300,
        "Statistic":          "Sum",
        "AlarmDescription":   "Falha em task do Glue — pipeline pode estar interrompido",
        "Dimensions":         [{"Name": "JobName", "Value": "fintech-bronze-job"}],
    },
]


# ─── Setup ────────────────────────────────────────────────────────────────────

def setup_cloudwatch_alarms() -> None:
    if not SNS_TOPIC_ARN:
        raise ValueError("SNS_TOPIC_ARN nao configurado no .env.aws — necessario para alarmes")

    cw = boto3.client("cloudwatch", region_name=AWS_REGION)

    print(f"\n{'='*60}")
    print(f"  CLOUDWATCH ALARMS  [namespace={_NAMESPACE}]")
    print(f"{'='*60}\n")

    for alarm in _ALARMS:
        namespace = alarm.pop("Namespace", _NAMESPACE)
        cw.put_metric_alarm(
            AlarmName=            alarm["AlarmName"],
            Namespace=            namespace,
            MetricName=           alarm["MetricName"],
            Statistic=            alarm["Statistic"],
            Period=               alarm["Period"],
            EvaluationPeriods=    alarm["EvaluationPeriods"],
            Threshold=            alarm["Threshold"],
            ComparisonOperator=   alarm["ComparisonOperator"],
            AlarmDescription=     alarm["AlarmDescription"],
            Dimensions=           alarm["Dimensions"],
            AlarmActions=         [SNS_TOPIC_ARN],
            OKActions=            [SNS_TOPIC_ARN],
            TreatMissingData=     "notBreaching",
        )
        print(f"  [OK] {alarm['AlarmName']}")

    print(f"\n  {len(_ALARMS)} alarmes configurados → {SNS_TOPIC_ARN}\n")


# ─── Publicacao de metricas customizadas (chamado pelo pipeline) ──────────────

def publish_pipeline_metric(
    metric_name: str,
    value: float,
    unit: str = "None",
    dimensions: list[dict] | None = None,
) -> None:
    """
    Publica metrica customizada no namespace FintechPipeline.
    Chamado pelos jobs Bronze/Silver/Gold ao final de cada run.
    Alimenta os alarmes configurados acima.
    """
    cw = boto3.client("cloudwatch", region_name=AWS_REGION)
    cw.put_metric_data(
        Namespace=  _NAMESPACE,
        MetricData=[{
            "MetricName": metric_name,
            "Value":      value,
            "Unit":       unit,
            "Timestamp":  datetime.now(tz=timezone.utc),
            "Dimensions": dimensions or [],
        }],
    )


if __name__ == "__main__":
    setup_cloudwatch_alarms()
