CREATE TEMP TABLE truth AS
SELECT
    subscriber_key,
    CAST(churn_day_index AS INTEGER) AS churn_day_index,
    CAST(churned AS BOOLEAN) AS churned,
    CASE WHEN churn_day_index >= 0 THEN getvariable('period_start') + CAST(churn_day_index AS INTEGER) END AS churn_date
FROM read_csv(getvariable('truth_path'), header = true);

SELECT CASE WHEN count(*) != getvariable('subscribers')
    OR count(DISTINCT subscriber_key) != count(*)
    OR count(*) FILTER (WHERE churn_day_index IS NULL OR churned IS NULL
        OR churn_day_index < -1 OR churn_day_index >= getvariable('period_days')
        OR churned != (churn_day_index >= 0)) > 0
    THEN error('Invalid churn_truth keys, dates or labels') END
FROM truth;

CREATE TEMP TABLE telemetry_daily AS
SELECT
    trim(node_id) AS node_id,
    CAST(try_cast(ts AS TIMESTAMP) AS DATE) AS event_date,
    avg(error_rate ORDER BY error_rate) AS error_rate
FROM read_json(getvariable('telemetry_path'), format = 'newline_delimited',
    columns = {ts: 'VARCHAR', node_id: 'VARCHAR', error_rate: 'DOUBLE'}, ignore_errors = true)
WHERE nullif(trim(node_id), '') IS NOT NULL AND try_cast(ts AS TIMESTAMP) IS NOT NULL
    AND error_rate BETWEEN 0 AND 1
GROUP BY node_id, event_date;

CREATE TEMP TABLE tickets AS
WITH typed AS (
    SELECT trim(subscriber_key) AS subscriber_key, trim(ticket_id) AS ticket_id,
        try_cast(created_ts AS TIMESTAMP) AS created_at, lower(trim(category)) AS category
    FROM read_csv(getvariable('tickets_path'), header = true, all_varchar = true,
        strict_mode = false, ignore_errors = true)
)
SELECT sample, subscriber_key, count(DISTINCT ticket_id) AS tickets_count_30d,
    count(DISTINCT ticket_id) FILTER (WHERE category = 'quality') AS quality_count
FROM typed
JOIN windows ON created_at >= cutoff - INTERVAL 30 DAY AND created_at < cutoff
WHERE nullif(subscriber_key, '') IS NOT NULL AND nullif(ticket_id, '') IS NOT NULL
GROUP BY sample, subscriber_key;

CREATE TEMP TABLE cdr_features AS
WITH typed AS (
    SELECT trim(subscriber_key) AS subscriber_key, trim(node_id) AS node_id, trim(record_id) AS record_id,
        try_cast(event_ts AS TIMESTAMP) AS event_at, try_cast(ingest_ts AS TIMESTAMP) AS ingested_at,
        lower(trim(service_type)) AS service_type,
        greatest(try_cast(bytes_up AS BIGINT), 0) + greatest(try_cast(bytes_down AS BIGINT), 0) AS bytes,
        greatest(try_cast(duration_sec AS BIGINT), 0) AS duration_sec,
        greatest(try_cast(charge AS DECIMAL(18, 4)), 0) AS charge
    FROM read_csv(getvariable('cdr_path'), header = true, all_varchar = true,
        strict_mode = false, ignore_errors = true)
), clean AS (
    SELECT DISTINCT subscriber_key, node_id, record_id, event_at, ingested_at, service_type,
        bytes, duration_sec, charge, sample, cutoff
    FROM typed JOIN windows ON event_at >= cutoff - INTERVAL 30 DAY AND event_at < cutoff
    WHERE ingested_at < cutoff AND ingested_at >= event_at AND nullif(subscriber_key, '') IS NOT NULL
        AND service_type IN ('data', 'voice', 'sms')
        AND ((sample = 'train') = (left(md5(subscriber_key), 1) IN ('0', '1', '2', '3', '4', '5', '6', '7')))
)
SELECT clean.subscriber_key, sample, cutoff,
    count(*) AS events_count_30d,
    count(DISTINCT CAST(event_at AS DATE)) AS active_days_30d,
    date_diff('day', CAST(max(event_at) AS DATE), cutoff)::INTEGER AS recency_days,
    sum(CASE WHEN service_type = 'data' THEN bytes ELSE 0 END) / 1073741824.0 AS traffic_gib_30d,
    sum(CASE WHEN service_type = 'voice' THEN duration_sec ELSE 0 END) / 60.0 AS voice_minutes_30d,
    sum(charge)::DOUBLE AS charge_sum_30d,
    sum(CASE WHEN event_at >= cutoff - INTERVAL 15 DAY AND service_type = 'data' THEN bytes ELSE 0 END) AS recent_bytes,
    sum(CASE WHEN event_at < cutoff - INTERVAL 15 DAY AND service_type = 'data' THEN bytes ELSE 0 END) AS earlier_bytes,
    avg(round(telemetry_daily.error_rate, 8)::DECIMAL(14, 8)) AS node_error_rate_mean_30d
FROM clean
LEFT JOIN telemetry_daily ON clean.node_id = telemetry_daily.node_id AND CAST(event_at AS DATE) = event_date
GROUP BY clean.subscriber_key, sample, cutoff;

SELECT CASE WHEN count(*) > 0 THEN error('Active CDR subscribers are missing from churn_truth') END
FROM cdr_features ANTI JOIN truth USING (subscriber_key);

CREATE TEMP TABLE labeled_features AS
SELECT f.subscriber_key, f.sample, f.cutoff,
    CAST(coalesce(churn_date >= f.cutoff AND churn_date < f.cutoff + INTERVAL 30 DAY, false) AS INTEGER) AS churn,
    events_count_30d, active_days_30d, recency_days, traffic_gib_30d, voice_minutes_30d, charge_sum_30d,
    coalesce(tickets_count_30d, 0) AS tickets_count_30d,
    coalesce(quality_count / nullif(tickets_count_30d, 0), 0.0) AS quality_tickets_share_30d,
    (recent_bytes - earlier_bytes) / nullif(earlier_bytes, 0) AS traffic_change_ratio_30d,
    node_error_rate_mean_30d
FROM cdr_features f
JOIN truth USING (subscriber_key)
LEFT JOIN tickets t ON f.subscriber_key = t.subscriber_key AND f.sample = t.sample
WHERE churn_date IS NULL OR churn_date >= f.cutoff;
