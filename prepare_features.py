import argparse
import hashlib
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb
import pyarrow.parquet as pq
from zipfile64.support import patched

from dataset import FEATURE_COLUMNS


logger = logging.getLogger(__name__)
SOURCES = {"cdr": "cdr.csv", "tickets": "tickets.csv", "telemetry": "telemetry.jsonl"}


def extract_feature_inputs(archive: ZipFile, destination: Path, cutoffs: list[date], days: int) -> dict:
    feature_dates = sorted({cutoff - timedelta(days=offset) for cutoff in cutoffs for offset in range(1, days + 1)})
    paths = {}
    for source, file_name in SOURCES.items():
        members = [f"raw/{source}/dt={day.isoformat()}/{file_name}" for day in feature_dates]
        missing = set(members).difference(archive.namelist())
        if missing:
            raise ValueError(f"Missing {source} partitions: {', '.join(sorted(missing))}")
        paths[source] = [Path(archive.extract(member, destination)).as_posix() for member in members]
        logger.info("Extracted %d %s partitions", len(members), source)
    paths["truth"] = Path(archive.extract("reference/churn_truth.csv", destination)).as_posix()
    return paths


def build_features(archive_path: Path, config_path: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    target = config["target"]
    if target != {"definition": "dated_churn", "horizon_days": 30, "lookback_days": 30}:
        raise ValueError("Feature preparation requires 30-day lookback and dated 30-day churn")
    cutoffs = [date.fromisoformat(config["split"][key]) for key in ("train_cutoff", "test_cutoff")]
    lookback = timedelta(days=target["lookback_days"])
    horizon = timedelta(days=target["horizon_days"])
    output_path = config_path.parent / config["input_path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sql = Path(__file__).with_name("prepare_features.sql").read_text(encoding="utf-8")

    with TemporaryDirectory(dir=output_path.parent, prefix=".features-") as temp_dir:
        work_dir = Path(temp_dir)
        with patched(), ZipFile(archive_path) as archive:
            passport = json.loads(archive.read("reference/passport.json"))
            period_start = date.fromisoformat(passport["period_start"])
            period_end = period_start + timedelta(days=passport["period_days"])
            if cutoffs[0] - lookback < period_start or cutoffs[-1] + horizon > period_end:
                raise ValueError("At least one feature or label window exceeds the source period")
            if cutoffs[0] + horizon > cutoffs[-1]:
                raise ValueError("Training label window overlaps the test label window")
            manifest_hash = hashlib.sha256(archive.read("MANIFEST.csv")).hexdigest()
            paths = extract_feature_inputs(archive, work_dir, cutoffs, target["lookback_days"])

        provenance = {
            "target": target,
            "period_start": period_start.isoformat(),
            "period_end_exclusive": period_end.isoformat(),
            "generator_version": passport["generator_version"],
            "level": passport["level"],
            "source_seed": passport["seed"],
            "archive_manifest_sha256": manifest_hash,
        }
        with duckdb.connect(config={"threads": "2", "memory_limit": "1500MB"}) as db:
            for name, value in paths.items():
                db.execute(f"SET VARIABLE {name}_path = ?", [value])
            db.execute("SET VARIABLE period_start = ?", [period_start])
            db.execute("SET VARIABLE period_days = ?", [passport["period_days"]])
            db.execute("SET VARIABLE subscribers = ?", [passport["subscribers"]])
            db.execute("CREATE TEMP TABLE windows (sample VARCHAR, cutoff DATE)")
            db.executemany("INSERT INTO windows VALUES (?, ?)", zip(("train", "test"), cutoffs))
            db.execute(sql)
            feature_columns = ", ".join(FEATURE_COLUMNS)
            table = db.execute(f"""
                SELECT subscriber_key, sample, cutoff, churn, {feature_columns}
                FROM labeled_features ORDER BY sample, subscriber_key
            """).to_arrow_table()
            counts = db.execute("""
                SELECT sample, count(*), sum(churn) FROM labeled_features GROUP BY sample ORDER BY sample
            """).fetchall()
        if len(counts) != 2 or any(not 0 < positive < size for _, size, positive in counts):
            raise ValueError(f"Both target classes are required at both cutoffs: {counts}")
        table = table.replace_schema_metadata({b"churn_provenance": json.dumps(provenance).encode()})
        staged_path = work_dir / "features.parquet"
        pq.write_table(table, staged_path, compression="snappy")
        staged_path.replace(output_path)
        logger.info("Saved %d rows to %s; sample, rows, positives: %s", len(table), output_path, counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build point-in-time features from the synthetic TDG archive")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--config", default=Path("config.json"), type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_features(args.archive, args.config.resolve())


if __name__ == "__main__":
    main()
