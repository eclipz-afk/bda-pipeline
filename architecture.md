# Архитектура

```mermaid
flowchart LR
    subgraph hw ["Домашние работы · подготовка в Spark"]
        cdr[CDR]
        tickets[Tickets]
        telemetry[Telemetry]
        clean[Очистка, агрегация и соединения]
        features[10 признаков на абонента за период до среза]
        label[Метка churn по CDR за 14 дней после среза]
        cdr --> clean
        tickets --> clean
        telemetry --> clean
        clean --> features
        cdr --> label
    end
    parquet[("data/modeling_dataset.parquet")]
    features --> parquet
    label --> parquet
    subgraph cli ["Практика 6.1 · запуск train.py"]
        read[Чтение и проверка Parquet]
        split[Train / validation из раннего среза, test из позднего]
        fit[Обучение Random Forest и XGBoost на train]
        select[Пороги по F1 и выбор модели по ROC-AUC на validation]
        test[Итоговая оценка на test]
        metrics["artifacts/metrics.json · метрики и пороги"]
        outputs["artifacts/runs/хеш/ · модель и CSV со скорами"]
        read --> split --> fit --> select --> test
        test --> outputs --> metrics
    end
    parquet --> read
```

Homework05 демонстрирует расчёт признаков в Spark на отдельном срезе. CDR дают признаки активности и потребления услуг, tickets — обращения по качеству связи, telemetry — среднюю долю ошибок узлов. CLI читает готовую витрину Homework07 со срезами 15 ноября и 1 декабря 2025 года.
