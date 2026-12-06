# Архитектура

```mermaid
flowchart LR
    subgraph source ["Источники TDG за 2025 год"]
        cdr["CDR"]
        tickets["Обращения"]
        telemetry["Телеметрия"]
        truth["churn_truth.csv · дата ухода"]
    end
    subgraph prep ["Подготовка витрины · DuckDB"]
        features["Очистка и десять признаков за 30 дней до T"]
        label["Метка по дате ухода в следующие 30 дней"]
    end
    cdr --> features
    tickets --> features
    telemetry --> features
    truth --> label
    store[("data/features.parquet")]
    remote[("DVC · Google Drive")]
    features --> store
    label --> store
    store <-->|dvc push / dvc pull| remote
    subgraph compose ["Docker Compose"]
        pipeline["pipeline · обучение, validation, поздний test"]
        db[("db · PostgreSQL")]
        bi["bi · Grafana"]
        pipeline --> db --> bi
    end
    store --> pipeline
    pipeline --> files[("artifacts/metrics.json и runs/хеш/ с моделью и CSV")]
```

Признаки рассчитываются до даты среза. Дата ухода используется при отборе абонентов в группе риска и построении метки. Train и validation относятся к раннему срезу, test — к более позднему. BI читает одну согласованную выгрузку метрик и скоров из PostgreSQL.
