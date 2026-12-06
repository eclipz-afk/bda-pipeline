import logging
from pathlib import PurePosixPath

import pandas as pd
import psycopg


logger = logging.getLogger(__name__)


def publish_results(database_url: str, metrics: dict, scores: pd.DataFrame) -> None:
    run_id = PurePosixPath(metrics["artifacts"]["model"]).parent.name
    metric_names = ("roc_auc", "average_precision", "positive_rate", "f1", "precision", "recall", "brier")
    metric_rows = []
    for model, result in metrics["models"].items():
        for split in ("validation", "test"):
            metric_rows.append((
                run_id, model, split, model == metrics["selected_model"], result["threshold"],
                metrics["target"]["horizon_days"], metrics["quality_gate"]["passed"],
                *(result[split][name] for name in metric_names),
            ))

    with psycopg.connect(database_url, connect_timeout=10) as connection:
        with connection.cursor() as cursor:
            # Serialize publishers and replace the dashboard snapshot in one transaction.
            cursor.execute("LOCK TABLE model_metrics, test_scores IN SHARE ROW EXCLUSIVE MODE")
            cursor.execute("DELETE FROM model_metrics")
            cursor.execute("DELETE FROM test_scores")
            with cursor.copy("""
                COPY model_metrics (run_id, model, split, selected, threshold, horizon_days, gate_passed,
                    roc_auc, average_precision, positive_rate, f1, precision, recall, brier) FROM STDIN
            """) as copy:
                for row in metric_rows:
                    copy.write_row(row)
            with cursor.copy("""
                COPY test_scores (run_id, subscriber_key, cutoff, churn, score, prediction) FROM STDIN
            """) as copy:
                for row in scores.itertuples(index=False, name=None):
                    copy.write_row((run_id, *row))
    logger.info("Published %d metrics and %d test scores to PostgreSQL", len(metric_rows), len(scores))
