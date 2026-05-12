from __future__ import annotations

import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_CUSTOMERS  = 100_000
N_MERCHANTS  = 20_000
N_MONTHS     = 1          # meses de transacoes geradas
BASE_DATE    = datetime(2024, 1, 1)
END_DATE     = BASE_DATE + timedelta(days=30 * N_MONTHS)
FRAUD_RATE   = 0.02       # 2% intencional

# em dev geramos 50K; troque para 10_000_000 para escala completa
N_TRANSACTIONS = 50_000

OUTPUT_DIR = Path(__file__).parent / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dominios
# ---------------------------------------------------------------------------

CHANNELS        = ["mobile", "web", "atm", "pos"]
PAYMENT_METHODS = ["credit", "debit", "pix"]
TX_STATUSES     = ["approved", "declined", "reversed", "chargeback"]
RISK_TIERS      = ["low", "medium", "high", "blacklisted"]
INCOME_BRACKETS = ["A", "B", "C", "D", "E"]
FRAUD_TYPES     = ["card_not_present", "account_takeover", "synthetic_identity", "friendly_fraud"]
CREDIT_EVENT_TYPES = ["payment_on_time", "late_payment", "delinquency", "default", "recovery"]
ALERT_TYPES     = ["velocity", "geo_anomaly", "device_change", "high_amount"]
SEVERITIES      = ["low", "medium", "high", "critical"]
COUNTRIES       = ["BR", "US", "AR", "CL", "MX", "CO", "PE"]
BR_STATES       = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "GO", "DF", "CE"]
MCC_CODES       = [
    "5411", "5912", "5812", "7011", "4111", "5311",
    "5999", "7372", "4814", "5734", "5045", "5065",
]

# ---------------------------------------------------------------------------
# Geradores de entidades base
# ---------------------------------------------------------------------------

def generate_customers(n: int) -> pd.DataFrame:
    records = []
    for _ in range(n):
        is_defaulted = random.random() < 0.05  # 5% inadimplentes
        credit_score = (
            random.randint(300, 550) if is_defaulted
            else random.randint(550, 850)
        )
        records.append({
            "customer_id":      str(uuid.uuid4()),
            "age":              random.randint(18, 75),
            "credit_score":     credit_score,
            "income_bracket":   random.choice(INCOME_BRACKETS),
            "account_age_days": random.randint(1, 3650),
            "country":          random.choices(COUNTRIES, weights=[70,10,5,5,4,3,3])[0],
            "state":            random.choice(BR_STATES),
            "is_defaulted":     is_defaulted,
        })
    return pd.DataFrame(records)


def generate_merchants(n: int) -> pd.DataFrame:
    records = []
    for _ in range(n):
        risk_tier      = random.choices(RISK_TIERS, weights=[60, 25, 10, 5])[0]
        chargeback_rate = (
            round(random.uniform(0.10, 0.40), 4) if risk_tier in ("high", "blacklisted")
            else round(random.uniform(0.001, 0.05), 4)
        )
        records.append({
            "merchant_id":     str(uuid.uuid4()),
            "name":            f"Merchant_{random.randint(1000, 9999)}",
            "category":        random.choice(MCC_CODES),
            "country":         random.choices(COUNTRIES, weights=[70,10,5,5,4,3,3])[0],
            "risk_tier":       risk_tier,
            "avg_ticket":      round(random.uniform(5.0, 2000.0), 2),
            "chargeback_rate": chargeback_rate,
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Gerador de transacoes com padroes de fraude embutidos
# ---------------------------------------------------------------------------

def _random_timestamp(start: datetime, end: datetime) -> datetime:
    delta = (end - start).total_seconds()
    return start + timedelta(seconds=random.uniform(0, delta))


def generate_transactions(
    customers: pd.DataFrame,
    merchants: pd.DataFrame,
    n: int,
) -> pd.DataFrame:
    customer_ids  = customers["customer_id"].tolist()
    merchant_ids  = merchants["merchant_id"].tolist()

    # pre-separar merchants blacklisted para padroes de fraude
    blacklisted = merchants.loc[
        merchants["risk_tier"] == "blacklisted", "merchant_id"
    ].tolist()

    records         = []
    fraud_labels    = []
    n_fraud         = int(n * FRAUD_RATE)
    fraud_customer_ids = random.sample(customer_ids, min(500, len(customer_ids)))

    # ── Transacoes legitimas ──────────────────────────────────────────────────
    for i in range(n - n_fraud):
        ts = _random_timestamp(BASE_DATE, END_DATE)

        # ~3% de registros com problemas de qualidade intencionais
        amount = (
            round(random.uniform(-500, -1), 2)   # amount negativo (erro)
            if random.random() < 0.015
            else round(random.uniform(1.0, 5000.0), 2)
        )
        status = (
            random.choice(["APPROVED", "DECLINED"])  # uppercase invalido (erro)
            if random.random() < 0.01
            else random.choices(TX_STATUSES, weights=[75, 15, 7, 3])[0]
        )

        rec = {
            "transaction_id": str(uuid.uuid4()),
            "customer_id":    random.choice(customer_ids),
            "merchant_id":    random.choice(merchant_ids),
            "amount":         amount,
            "timestamp":      ts,
            "channel":        random.choice(CHANNELS),
            "payment_method": random.choice(PAYMENT_METHODS),
            "status":         status,
            "country":        random.choices(COUNTRIES, weights=[70,10,5,5,4,3,3])[0],
        }
        records.append(rec)
        fraud_labels.append({
            "transaction_id": rec["transaction_id"],
            "is_fraud":       False,
            "fraud_type":     None,
            "detected_at":    None,
            "confirmed_at":   None,
        })

    # ── Transacoes fraudulentas com padroes realistas ─────────────────────────
    for i in range(n_fraud):
        fraud_type  = random.choice(FRAUD_TYPES)
        customer_id = random.choice(fraud_customer_ids)
        ts          = _random_timestamp(BASE_DATE, END_DATE)

        # Padrao 1 — velocity anomaly: valor alto + canal mobile
        if fraud_type == "card_not_present":
            amount  = round(random.uniform(800.0, 8000.0), 2)
            channel = "mobile"
            country = "BR"

        # Padrao 2 — account takeover: transacao em pais diferente do perfil
        elif fraud_type == "account_takeover":
            amount  = round(random.uniform(200.0, 3000.0), 2)
            channel = random.choice(["web", "mobile"])
            country = random.choice(["US", "AR", "CL", "MX"])  # geo jump

        # Padrao 3 — synthetic identity: amount normal mas merchant blacklisted
        elif fraud_type == "synthetic_identity":
            amount  = round(random.uniform(50.0, 500.0), 2)
            channel = random.choice(CHANNELS)
            country = "BR"

        # Padrao 4 — friendly fraud: chargeback depois de aprovado
        else:
            amount  = round(random.uniform(100.0, 2000.0), 2)
            channel = random.choice(["web", "mobile"])
            country = "BR"

        merchant_id = (
            random.choice(blacklisted) if blacklisted and fraud_type == "synthetic_identity"
            else random.choice(merchant_ids)
        )

        detected_at  = ts + timedelta(hours=random.uniform(0.5, 48))
        confirmed_at = (
            detected_at + timedelta(hours=random.uniform(24, 120))
            if random.random() < 0.70  # 70% confirmadas, 30% so detectadas
            else None
        )

        rec = {
            "transaction_id": str(uuid.uuid4()),
            "customer_id":    customer_id,
            "merchant_id":    merchant_id,
            "amount":         amount,
            "timestamp":      ts,
            "channel":        channel,
            "payment_method": random.choice(PAYMENT_METHODS),
            "status":         random.choices(
                ["approved", "chargeback"], weights=[60, 40]
            )[0],
            "country":        country,
        }
        records.append(rec)
        fraud_labels.append({
            "transaction_id": rec["transaction_id"],
            "is_fraud":       True,
            "fraud_type":     fraud_type,
            "detected_at":    detected_at,
            "confirmed_at":   confirmed_at,
        })

    df_tx     = pd.DataFrame(records)
    df_labels = pd.DataFrame(fraud_labels)

    # embaralhar para nao ter todas as fraudes no final
    idx = np.random.permutation(len(df_tx))
    return df_tx.iloc[idx].reset_index(drop=True), df_labels.iloc[idx].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Gerador de credit_events
# ---------------------------------------------------------------------------

def generate_credit_events(customers: pd.DataFrame, n_per_customer: int = 5) -> pd.DataFrame:
    records = []
    for _, cust in customers.iterrows():
        # clientes inadimplentes tem mais eventos negativos
        weights = (
            [10, 25, 30, 25, 10] if cust["is_defaulted"]
            else [60, 20, 10, 5, 5]
        )
        n_events = random.randint(1, n_per_customer)
        ts = _random_timestamp(BASE_DATE - timedelta(days=365), END_DATE)

        for _ in range(n_events):
            event_type = random.choices(CREDIT_EVENT_TYPES, weights=weights)[0]
            days_late  = (
                0 if event_type == "payment_on_time"
                else random.randint(1, 180) if event_type in ("late_payment", "delinquency")
                else random.randint(60, 730) if event_type == "default"
                else 0
            )
            records.append({
                "event_id":    str(uuid.uuid4()),
                "customer_id": cust["customer_id"],
                "event_type":  event_type,
                "amount":      round(random.uniform(50.0, 5000.0), 2),
                "days_late":   days_late,
                "timestamp":   ts + timedelta(days=random.randint(0, 30)),
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Gerador de risk_alerts
# ---------------------------------------------------------------------------

def generate_risk_alerts(
    transactions: pd.DataFrame,
    fraud_labels: pd.DataFrame,
) -> pd.DataFrame:
    # gerar alertas apenas para transacoes marcadas como fraude
    fraud_tx = transactions[
        transactions["transaction_id"].isin(
            fraud_labels.loc[fraud_labels["is_fraud"], "transaction_id"]
        )
    ]

    records = []
    for _, tx in fraud_tx.iterrows():
        alert_type = random.choice(ALERT_TYPES)
        severity   = random.choices(SEVERITIES, weights=[10, 30, 35, 25])[0]
        records.append({
            "alert_id":       str(uuid.uuid4()),
            "customer_id":    tx["customer_id"],
            "transaction_id": tx["transaction_id"],
            "alert_type":     alert_type,
            "severity":       severity,
            "timestamp":      tx["timestamp"] + timedelta(minutes=random.randint(1, 30)),
            "resolved":       random.random() < 0.60,
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Salvar datasets
# ---------------------------------------------------------------------------

def save(df: pd.DataFrame, name: str) -> None:
    path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"  {name:20s} → {len(df):>8,} registros  [{path}]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"\nGerando dados sinteticos  [seed={SEED}  n_transactions={N_TRANSACTIONS:,}]\n")

    print("[ customers ]")
    customers = generate_customers(N_CUSTOMERS)
    save(customers, "customers")

    print("[ merchants ]")
    merchants = generate_merchants(N_MERCHANTS)
    save(merchants, "merchants")

    print("[ transactions + fraud_labels ]")
    transactions, fraud_labels = generate_transactions(customers, merchants, N_TRANSACTIONS)
    save(transactions, "transactions")
    save(fraud_labels, "fraud_labels")

    print("[ credit_events ]")
    credit_events = generate_credit_events(customers, n_per_customer=5)
    save(credit_events, "credit_events")

    print("[ risk_alerts ]")
    risk_alerts = generate_risk_alerts(transactions, fraud_labels)
    save(risk_alerts, "risk_alerts")

    # ── Relatorio rapido ──────────────────────────────────────────────────────
    n_fraud   = fraud_labels["is_fraud"].sum()
    fraud_pct = n_fraud / len(fraud_labels) * 100
    print(f"\n--- Resumo ---")
    print(f"  Transacoes totais : {len(transactions):>8,}")
    print(f"  Fraudes           : {n_fraud:>8,}  ({fraud_pct:.2f}%)")
    print(f"  Alertas gerados   : {len(risk_alerts):>8,}")
    print(f"  Eventos de credito: {len(credit_events):>8,}")
    print(f"  Output dir        : {OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
