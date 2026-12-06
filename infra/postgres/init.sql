CREATE TABLE model_metrics (
    run_id text NOT NULL,
    model text NOT NULL,
    split text NOT NULL CHECK (split IN ('validation', 'test')),
    selected boolean NOT NULL,
    threshold double precision NOT NULL,
    horizon_days integer NOT NULL,
    gate_passed boolean NOT NULL,
    roc_auc double precision NOT NULL,
    average_precision double precision NOT NULL,
    positive_rate double precision NOT NULL,
    f1 double precision NOT NULL,
    precision double precision NOT NULL,
    recall double precision NOT NULL,
    brier double precision NOT NULL,
    PRIMARY KEY (model, split)
);

CREATE TABLE test_scores (
    run_id text NOT NULL,
    subscriber_key text PRIMARY KEY,
    cutoff date NOT NULL,
    churn smallint NOT NULL CHECK (churn IN (0, 1)),
    score double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    prediction smallint NOT NULL CHECK (prediction IN (0, 1))
);

\getenv reader_password GRAFANA_DB_PASSWORD
CREATE ROLE churn_reader LOGIN PASSWORD :'reader_password';
GRANT SELECT ON model_metrics, test_scores TO churn_reader;
