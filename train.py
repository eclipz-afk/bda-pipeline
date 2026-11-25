import argparse
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from xgboost import XGBClassifier

from dataset import FEATURE_COLUMNS, TARGET_COLUMN, load_dataset, prepare_splits


logger = logging.getLogger(__name__)


def train_models(config: dict, train_df: pd.DataFrame) -> dict[str, Pipeline | XGBClassifier]:
    common_parameters = {"random_state": config["seed"], "n_jobs": config["model_threads"]}
    models = {
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestClassifier(**config["random_forest"], **common_parameters),
        ),
        "xgboost": XGBClassifier(**config["xgboost"], **common_parameters),
    }
    features = train_df[FEATURE_COLUMNS]
    labels = train_df[TARGET_COLUMN]
    for name, model in models.items():
        started_at = perf_counter()
        logger.info("Training %s", name)
        model.fit(features, labels)
        logger.info("Trained %s in %.2f s", name, perf_counter() - started_at)
    return models


def select_threshold(labels: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[np.argmax(f1_values)])


def evaluate(labels: pd.Series, scores: np.ndarray, threshold: float) -> dict:
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def select_model(
    models: dict[str, Pipeline | XGBClassifier], validation_df: pd.DataFrame
) -> tuple[str, dict]:
    features = validation_df[FEATURE_COLUMNS]
    labels = validation_df[TARGET_COLUMN]
    comparisons = {}
    for name, model in models.items():
        scores = model.predict_proba(features)[:, 1]
        threshold = select_threshold(labels, scores)
        metrics = evaluate(labels, scores, threshold)
        comparisons[name] = {"threshold": threshold, "validation": metrics}
        logger.info(
            "validation %s: ROC-AUC %.5f, F1 %.5f, threshold %.8f",
            name,
            metrics["roc_auc"],
            metrics["f1"],
            threshold,
        )

    selected_model = max(comparisons, key=lambda name: comparisons[name]["validation"]["roc_auc"])
    logger.info("Selected %s by validation ROC-AUC", selected_model)
    return selected_model, comparisons


def evaluate_test(
    models: dict[str, Pipeline | XGBClassifier],
    selected_model: str,
    comparisons: dict,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    features = test_df[FEATURE_COLUMNS]
    labels = test_df[TARGET_COLUMN]
    test_scores_df = test_df[["subscriber_key", "cutoff", TARGET_COLUMN]].copy()
    for name, model in models.items():
        scores = model.predict_proba(features)[:, 1]
        threshold = comparisons[name]["threshold"]
        metrics = evaluate(labels, scores, threshold)
        comparisons[name]["test"] = metrics
        logger.info("test %s: ROC-AUC %.5f, F1 %.5f", name, metrics["roc_auc"], metrics["f1"])

        if name == selected_model:
            test_scores_df["score"] = scores.astype(float)
            test_scores_df["prediction"] = (scores >= threshold).astype(int)

    return test_scores_df


def save_results(output_dir: Path, model_bundle: dict, metrics: dict, test_scores_df: pd.DataFrame) -> None:
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_dir, prefix=".run-") as temp_dir:
        staged_dir = Path(temp_dir) / "results"
        staged_dir.mkdir()
        model_file = staged_dir / "model.joblib"
        scores_file = staged_dir / "test_scores.csv"
        joblib.dump(model_bundle, model_file, compress=3)
        test_scores_df.to_csv(scores_file, index=False, float_format="%.17g", lineterminator="\n")

        digest = hashlib.sha256()
        for path in (model_file, scores_file):
            with path.open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())
        run_dir = runs_dir / digest.hexdigest()
        try:
            staged_dir.rename(run_dir)
        except OSError:
            if not run_dir.is_dir():
                raise

        # Publish the metrics only after their model and scores are both available.
        metrics_file = output_dir / "metrics.json"
        staged_metrics = Path(temp_dir) / metrics_file.name
        metrics["artifacts"] = {
            "model": (run_dir / model_file.name).relative_to(output_dir).as_posix(),
            "test_scores": (run_dir / scores_file.name).relative_to(output_dir).as_posix(),
        }
        staged_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        staged_metrics.replace(metrics_file)

    logger.info("Saved metrics to %s", metrics_file)
    logger.info("Saved model to %s", run_dir / model_file.name)
    logger.info("Saved %d test scores to %s", len(test_scores_df), run_dir / scores_file.name)


def run(config_path: Path) -> None:
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    input_path = config_path.parent / config["input_path"]
    output_dir = config_path.parent / config["output_dir"]

    df = load_dataset(input_path)
    train_df, validation_df, test_df = prepare_splits(df, seed=config["seed"], **config["split"])
    models = train_models(config, train_df)
    selected_model, comparisons = select_model(models, validation_df)
    test_scores_df = evaluate_test(models, selected_model, comparisons, test_df)

    threshold = comparisons[selected_model]["threshold"]
    model_bundle = {
        "model": models[selected_model],
        "model_name": selected_model,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": threshold,
    }
    metrics = {
        "selected_model": selected_model,
        "selection_metric": "validation_roc_auc",
        "threshold": threshold,
        "seed": config["seed"],
        "cutoffs": {"train": config["split"]["train_cutoff"], "test": config["split"]["test_cutoff"]},
        "rows": {
            "input": len(df),
            "train": len(train_df),
            "validation": len(validation_df),
            "test": len(test_df),
        },
        "models": comparisons,
    }
    save_results(output_dir, model_bundle, metrics, test_scores_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the 14-day CDR inactivity models")
    parser.add_argument("--config", type=Path, default=Path("config.json"), help="Path to the JSON configuration")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.config)


if __name__ == "__main__":
    main()
