import json
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataset import FEATURE_COLUMNS, check_target_window, prepare_splits
from train import evaluate_quality_gate, model_parameters, run


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sample_project(tmp_path: Path) -> tuple[Path, Path, pd.DataFrame]:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    config["input_path"] = "features.parquet"
    config["model_threads"] = 1
    config["random_forest"]["n_estimators"] = 5
    config["xgboost"]["n_estimators"] = 5
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    rows = []
    for sample, size in (("train", 40), ("test", 20)):
        for index in range(size):
            rows.append({
                "subscriber_key": f"{sample}-{index:02}",
                "sample": sample,
                "cutoff": date.fromisoformat(config["split"][f"{sample}_cutoff"]),
                "churn": index % 2,
                **{name: float(index % 2) for name in FEATURE_COLUMNS},
            })
    frame = pd.DataFrame(rows)
    provenance = {
        "target": config["target"],
        "period_start": "2025-01-01",
        "period_end_exclusive": "2026-01-01",
    }
    parquet_path = tmp_path / config["input_path"]
    table = pa.Table.from_pandas(frame).replace_schema_metadata({b"churn_provenance": json.dumps(provenance).encode()})
    pq.write_table(table, parquet_path)
    return config_path, parquet_path, frame


def test_model_config_overrides_global_defaults() -> None:
    config = {"seed": 143, "model_threads": 2, "xgboost": {"n_jobs": 1, "max_depth": 4}}
    assert model_parameters(config, "xgboost") == {"random_state": 143, "n_jobs": 1, "max_depth": 4}


def test_rejects_incomplete_future_window(sample_project) -> None:
    config_path, parquet_path, _ = sample_project
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["split"]["test_cutoff"] = "2025-12-15"
    with pytest.raises(ValueError, match="test label window"):
        check_target_window(parquet_path, config["target"], config["split"])


def test_rejects_overlapping_future_windows(sample_project) -> None:
    config_path, parquet_path, _ = sample_project
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["split"]["test_cutoff"] = "2025-11-15"
    with pytest.raises(ValueError, match="Training label window"):
        check_target_window(parquet_path, config["target"], config["split"])


def test_subscriber_cannot_cross_cutoffs(sample_project) -> None:
    config_path, _, frame = sample_project
    config = json.loads(config_path.read_text(encoding="utf-8"))
    frame.loc[frame.index[-1], "subscriber_key"] = frame.iloc[0]["subscriber_key"]
    with pytest.raises(ValueError, match="unique across both cutoffs"):
        prepare_splits(frame, seed=config["seed"], **config["split"])


def test_quality_gate_requires_improvement_over_prevalence() -> None:
    validation = {"average_precision": 0.1, "positive_rate": 0.1, "roc_auc": 0.9}
    thresholds = {"min_validation_roc_auc": 0.6, "min_validation_ap_lift": 1.05}
    assert evaluate_quality_gate(validation, thresholds)["passed"] is False


def test_pipeline_reuses_artifacts_after_repeat(sample_project, monkeypatch) -> None:
    config_path, _, _ = sample_project
    monkeypatch.delenv("PIPELINE_DATABASE_URL", raising=False)
    run(config_path)
    output = config_path.parent / "artifacts"
    before = (output / "metrics.json").read_bytes()
    metrics = json.loads(before)
    scores = pd.read_csv(output / metrics["artifacts"]["test_scores"])
    assert len(scores) == 20 and scores["subscriber_key"].is_unique
    assert metrics["target"]["horizon_days"] == 30
    assert metrics["quality_gate"]["passed"]

    run(config_path)
    assert (output / "metrics.json").read_bytes() == before
    assert len(list((output / "runs").iterdir())) == 1
