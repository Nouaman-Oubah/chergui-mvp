"""Lakehouse pipeline: raw -> bronze -> silver -> gold, using DuckDB.

bronze : each source read as-is into Parquet, plus lineage (_source_file, _ingested_at)
silver : one clean, unified schema. Customer codes and product references from the four
         regional systems are mapped to master IDs; duplicates removed; bad rows quarantined.
gold   : business tables the dashboard, models and AI assistant read.
"""
from __future__ import annotations

import datetime as dt
import shutil
import time

import duckdb
import pandas as pd

from .config import RAW, BRONZE, SILVER, GOLD, WAREHOUSE


def _p(path) -> str:
    return str(path).replace("\\", "/")


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    WAREHOUSE.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(WAREHOUSE), read_only=read_only)


DEPOT_FROM_PATH = r"regexp_extract(replace(filename, '\', '/'), '/([A-Z]{3})/[^/]+$', 1)"


def build_bronze(con):
    for d in (BRONZE, SILVER, GOLD):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    now = dt.datetime.now().isoformat(timespec="seconds")
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze; CREATE SCHEMA IF NOT EXISTS silver; CREATE SCHEMA IF NOT EXISTS gold;")

    con.execute(f"""
        CREATE OR REPLACE TABLE bronze.erp_sales AS
        SELECT *, {DEPOT_FROM_PATH} AS _depot, filename AS _source_file, TIMESTAMP '{now}' AS _ingested_at
        FROM read_parquet('{_p(RAW)}/erp_sap/*/*.parquet', filename=true)""")

    frames = []
    for f in sorted((RAW / "excel_regions").glob("*/*.xlsx")):
        df = pd.read_excel(f, dtype=str)
        df["_depot"] = f.parent.name
        df["_source_file"] = str(f)
        frames.append(df)
    excel = pd.concat(frames, ignore_index=True)
    excel.columns = ["order_no", "date_txt", "client_code", "designation", "quantite", "prix_unitaire",
                     "remise_pct", "total_ttc", "_depot", "_source_file"]
    con.register("excel_df", excel)
    con.execute(f"CREATE OR REPLACE TABLE bronze.excel_sales AS SELECT *, TIMESTAMP '{now}' AS _ingested_at FROM excel_df")
    con.unregister("excel_df")

    con.execute(f"""
        CREATE OR REPLACE TABLE bronze.pos_tickets AS
        SELECT *, {DEPOT_FROM_PATH} AS _depot, filename AS _source_file, TIMESTAMP '{now}' AS _ingested_at
        FROM read_json('{_p(RAW)}/pos_app/*/*.jsonl', format='newline_delimited', filename=true)""")

    con.execute(f"""
        CREATE OR REPLACE TABLE bronze.legacy_sales AS
        SELECT *, {DEPOT_FROM_PATH} AS _depot, filename AS _source_file, TIMESTAMP '{now}' AS _ingested_at
        FROM read_csv('{_p(RAW)}/legacy_csv/*/*.csv', delim=';', decimal_separator=',', header=true,
                      filename=true, types={{'client': 'VARCHAR', 'date_cmd': 'VARCHAR'}})""")

    con.execute(f"""CREATE OR REPLACE TABLE bronze.stock AS SELECT *, filename AS _source_file
        FROM read_csv('{_p(RAW)}/wms_stock/*/*.csv', header=true, filename=true)""")
    con.execute(f"""CREATE OR REPLACE TABLE bronze.production AS SELECT *, filename AS _source_file
        FROM read_json('{_p(RAW)}/plants/*.json', filename=true)""")
    con.execute(f"CREATE OR REPLACE TABLE bronze.customers AS SELECT * FROM read_csv('{_p(RAW)}/crm/customers_master.csv', header=true)")
    con.execute(f"CREATE OR REPLACE TABLE bronze.sales_reps AS SELECT * FROM read_csv('{_p(RAW)}/crm/sales_reps.csv', header=true)")
    con.execute(f"CREATE OR REPLACE TABLE bronze.feedback AS SELECT * FROM read_json('{_p(RAW)}/crm/customer_feedback.jsonl', format='newline_delimited')")
    con.execute(f"CREATE OR REPLACE TABLE bronze.products AS SELECT * FROM read_csv('{_p(RAW)}/reference/product_catalog.csv', header=true)")
    con.execute(f"CREATE OR REPLACE TABLE bronze.depots AS SELECT * FROM read_csv('{_p(RAW)}/reference/depots.csv', header=true)")
    con.execute(f"CREATE OR REPLACE TABLE bronze.weather AS SELECT * FROM read_csv('{_p(RAW)}/external/weather_daily.csv', header=true)")
    con.execute(f"CREATE OR REPLACE TABLE bronze.receivables AS SELECT * FROM read_csv('{_p(RAW)}/finance/receivables_monthly.csv', header=true)")


NORM = "regexp_replace(replace(lower(strip_accents(trim({x}))), ',', '.'), '\\s+', '', 'g')"


def build_silver(con):
    con.execute("""
        CREATE OR REPLACE TABLE silver.products AS
        SELECT sku, name, category, price_mad, cost_mad, shelf_life_days, legacy_article_code, pos_ref
        FROM bronze.products;
        CREATE OR REPLACE TABLE silver.depots AS SELECT * FROM bronze.depots;
        CREATE OR REPLACE TABLE silver.sales_reps AS SELECT * FROM bronze.sales_reps;
        CREATE OR REPLACE TABLE silver.customers AS
        SELECT c.customer_id, c.legacy_code, c.source_system, c.name, c.type, c.depot, c.city, c.region,
               c.lat, c.lon, c.rep_id, r.rep_name, CAST(c.onboard_date AS DATE) AS onboard_date, c.credit_limit_mad
        FROM bronze.customers c LEFT JOIN bronze.sales_reps r USING (rep_id);
    """)
    norm_name = NORM.format(x="name")
    norm_des = NORM.format(x="designation")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE staged AS
        SELECT 'erp_parquet' AS source_system, _depot AS depot, order_id, CAST(order_date AS DATE) AS date,
               customer_code AS legacy_code, sku AS product_ref, 'sku' AS ref_kind,
               CAST(qty AS INTEGER) AS qty, unit_price, discount_pct, line_amount AS amount, _source_file
        FROM bronze.erp_sales
        UNION ALL
        SELECT 'excel', _depot, order_no, strptime(date_txt, '%d/%m/%Y')::DATE, client_code, designation, 'name',
               CAST(quantite AS INTEGER), CAST(prix_unitaire AS DOUBLE), CAST(remise_pct AS DOUBLE),
               CAST(total_ttc AS DOUBLE), _source_file
        FROM bronze.excel_sales
        UNION ALL
        SELECT 'pos_json', _depot, ticket, CAST(to_timestamp(ts) AS DATE), client.id, it.ref, 'pos_ref',
               CAST(it.q AS INTEGER), it.p, it.r, round(it.q * it.p * (1 - it.r / 100), 2), _source_file
        FROM (SELECT *, unnest(items) AS it FROM bronze.pos_tickets)
        UNION ALL
        SELECT 'csv_fr', _depot, num_bl, strptime(date_cmd, '%d-%m-%Y')::DATE, NULLIF(trim(client), ''), article,
               'legacy_article', CAST(qte AS INTEGER), pu, remise, montant, _source_file
        FROM bronze.legacy_sales;

        CREATE OR REPLACE TEMP TABLE mapped AS
        WITH dedup AS (
            SELECT *, row_number() OVER (PARTITION BY source_system, depot, order_id, product_ref, qty, amount
                                         ORDER BY _source_file) AS rn
            FROM staged
        )
        SELECT d.*, c.customer_id,
               coalesce(p1.sku, p2.sku, p3.sku, p4.sku) AS sku
        FROM dedup d
        LEFT JOIN silver.customers c ON c.depot = d.depot AND c.legacy_code = d.legacy_code
        LEFT JOIN silver.products p1 ON d.ref_kind = 'sku' AND p1.sku = d.product_ref
        LEFT JOIN silver.products p2 ON d.ref_kind = 'pos_ref' AND p2.pos_ref = d.product_ref
        LEFT JOIN silver.products p3 ON d.ref_kind = 'legacy_article' AND p3.legacy_article_code = d.product_ref
        LEFT JOIN silver.products p4 ON d.ref_kind = 'name' AND {NORM.format(x='p4.name')} = {NORM.format(x='d.product_ref')};

        CREATE OR REPLACE TABLE silver.sales_lines AS
        SELECT order_id, date, depot, customer_id, sku, qty, unit_price, discount_pct, amount,
               qty < 0 AS is_return, source_system, _source_file AS source_file
        FROM mapped WHERE rn = 1 AND customer_id IS NOT NULL AND sku IS NOT NULL;

        CREATE OR REPLACE TABLE silver.quarantine AS
        SELECT source_system, depot, order_id, date, legacy_code, product_ref, qty, amount, _source_file AS source_file,
               CASE WHEN legacy_code IS NULL THEN 'missing customer code'
                    WHEN customer_id IS NULL THEN 'unknown customer code'
                    ELSE 'unknown product reference' END AS reason
        FROM mapped WHERE rn = 1 AND (customer_id IS NULL OR sku IS NULL);

        CREATE OR REPLACE TABLE silver.data_quality AS
        SELECT source_system,
               count(DISTINCT _source_file) AS files,
               count(*) AS rows_received,
               count(*) FILTER (WHERE rn > 1) AS duplicates_removed,
               count(*) FILTER (WHERE rn = 1 AND (customer_id IS NULL OR sku IS NULL)) AS rows_quarantined,
               count(*) FILTER (WHERE rn = 1 AND customer_id IS NOT NULL AND sku IS NOT NULL) AS rows_loaded,
               count(*) FILTER (WHERE rn = 1 AND ref_kind = 'name' AND product_ref <> (SELECT name FROM silver.products p WHERE p.sku = mapped.sku)) AS product_names_normalised,
               count(*) FILTER (WHERE qty < 0) AS return_lines,
               min(date) AS first_date, max(date) AS last_date
        FROM mapped GROUP BY source_system;
    """)

    con.execute("""
        CREATE OR REPLACE TABLE silver.stock_daily AS
        SELECT CAST(date AS DATE) AS date, depot, sku, opening, received, shipped, expired, closing,
               closing = 0 AS stockout FROM bronze.stock;
        CREATE OR REPLACE TABLE silver.production_daily AS
        SELECT CAST(date AS DATE) AS date, plant, plant_name, line_downtime_min, o.sku, o.units
        FROM (SELECT *, unnest(output) AS o FROM bronze.production);
        CREATE OR REPLACE TABLE silver.weather AS
        SELECT CAST(w.date AS DATE) AS date, d.depot, w.city, w.tmax_c
        FROM bronze.weather w JOIN bronze.depots d USING (city);
        CREATE OR REPLACE TABLE silver.receivables AS
        SELECT CAST(snapshot_date AS DATE) AS snapshot_date, customer_id, outstanding_mad, days_overdue
        FROM bronze.receivables;
    """)
    # Feedback: tag topic + sentiment with keyword rules (French, Darija, Arabic).
    # In production this is a good job for Claude; rules keep the MVP free and offline.
    con.execute(r"""
        CREATE OR REPLACE TABLE silver.feedback AS
        SELECT f.feedback_id, CAST(f.date AS DATE) AS date, f.customer_id, c.depot, c.region, f.channel, f.text,
          CASE
            WHEN regexp_matches(lower(f.text), 'retard|pas passé|rupture|incomplète|t3ttel|ma wselch|تأخر') THEN 'Livraison'
            WHEN regexp_matches(lower(f.text), 'concurrent|prix|promo|2\+1|taman|الثمن|المنافس') THEN 'Prix / Concurrence'
            WHEN regexp_matches(lower(f.text), 'gonflé|acide|péremption|m7loulin|دافئ|التبريد') THEN 'Qualité'
            WHEN regexp_matches(lower(f.text), 'commercial|joindre|facture|avoir') THEN 'Service'
            WHEN regexp_matches(lower(f.text), 'pouvez-vous|voudrait|bghina|demande') THEN 'Demande'
            ELSE 'Satisfaction' END AS topic,
          CASE
            WHEN regexp_matches(lower(f.text), 'très bonne|adorent|à l''heure|très bien|bravo|ممتاز') THEN 'positif'
            WHEN regexp_matches(lower(f.text), 'pouvez-vous|voudrait|bghina|demande') THEN 'neutre'
            ELSE 'négatif' END AS sentiment
        FROM bronze.feedback f LEFT JOIN silver.customers c USING (customer_id);
    """)


def build_gold(con):
    con.execute("""
        CREATE OR REPLACE TABLE gold.sales_enriched AS
        SELECT s.*, p.name AS product_name, p.category, c.name AS customer_name, c.type AS customer_type,
               c.region, c.city, d.lat AS depot_lat, d.lon AS depot_lon,
               s.qty * p.cost_mad AS cogs, s.amount - s.qty * p.cost_mad AS gross_margin
        FROM silver.sales_lines s
        JOIN silver.products p USING (sku)
        JOIN silver.customers c USING (customer_id)
        JOIN silver.depots d ON d.depot = s.depot;

        CREATE OR REPLACE TABLE gold.daily_sales AS
        SELECT date, depot, region, sku, category, sum(qty) AS units, sum(amount) AS revenue_mad,
               sum(gross_margin) AS margin_mad, count(DISTINCT customer_id) AS customers
        FROM gold.sales_enriched WHERE NOT is_return GROUP BY ALL;

        CREATE OR REPLACE TABLE gold.monthly_region AS
        SELECT date_trunc('month', date)::DATE AS month, region, depot, sum(revenue_mad) AS revenue_mad,
               sum(margin_mad) AS margin_mad, sum(units) AS units
        FROM gold.daily_sales GROUP BY ALL;

        CREATE OR REPLACE TABLE gold.customer_360 AS
        WITH s AS (
            SELECT customer_id,
                   max(date) AS last_order_date,
                   count(DISTINCT order_id) AS orders_total,
                   sum(amount) AS revenue_total_mad,
                   sum(amount) FILTER (WHERE date > (SELECT max(date) FROM silver.sales_lines) - INTERVAL 90 DAY) AS revenue_90d_mad,
                   sum(amount) FILTER (WHERE date <= (SELECT max(date) FROM silver.sales_lines) - INTERVAL 90 DAY
                                       AND date > (SELECT max(date) FROM silver.sales_lines) - INTERVAL 180 DAY) AS revenue_prev_90d_mad,
                   count(DISTINCT order_id) FILTER (WHERE date > (SELECT max(date) FROM silver.sales_lines) - INTERVAL 30 DAY) AS orders_30d,
                   arg_max(sku, qty) AS top_sku
            FROM silver.sales_lines WHERE NOT is_return GROUP BY customer_id
        ), f AS (
            SELECT customer_id, count(*) AS feedback_count,
                   count(*) FILTER (WHERE sentiment = 'négatif') AS negative_feedback,
                   max(date) AS last_feedback_date
            FROM silver.feedback GROUP BY customer_id
        ), r AS (
            SELECT customer_id, outstanding_mad, days_overdue FROM silver.receivables
            WHERE snapshot_date = (SELECT max(snapshot_date) FROM silver.receivables)
        )
        SELECT c.*, s.last_order_date,
               (SELECT max(date) FROM silver.sales_lines) - s.last_order_date AS days_since_last_order,
               s.orders_total, round(s.revenue_total_mad, 2) AS revenue_total_mad,
               round(coalesce(s.revenue_90d_mad, 0), 2) AS revenue_90d_mad,
               round(coalesce(s.revenue_prev_90d_mad, 0), 2) AS revenue_prev_90d_mad,
               coalesce(s.orders_30d, 0) AS orders_30d, s.top_sku,
               coalesce(f.feedback_count, 0) AS feedback_count, coalesce(f.negative_feedback, 0) AS negative_feedback,
               coalesce(r.outstanding_mad, 0) AS outstanding_mad, coalesce(r.days_overdue, 0) AS days_overdue
        FROM silver.customers c LEFT JOIN s USING (customer_id) LEFT JOIN f USING (customer_id)
        LEFT JOIN r USING (customer_id);

        CREATE OR REPLACE TABLE gold.stock_status AS
        WITH last AS (SELECT max(date) AS d FROM silver.stock_daily)
        SELECT s.depot, s.sku, p.name AS product_name, p.shelf_life_days, s.closing AS stock_on_hand,
               avg(h.shipped) AS avg_daily_shipped_28d,
               sum(h.expired) AS expired_units_28d,
               sum(h.expired * p.cost_mad) AS expired_cost_mad_28d,
               count(*) FILTER (WHERE h.stockout) AS stockout_days_28d
        FROM silver.stock_daily s
        JOIN last ON s.date = last.d
        JOIN silver.products p USING (sku)
        JOIN silver.stock_daily h ON h.depot = s.depot AND h.sku = s.sku AND h.date > last.d - INTERVAL 28 DAY
        GROUP BY ALL;
    """)


def export_parquet(con):
    """Mirror every silver/gold table to Parquet in the lake, so any tool can read it."""
    for schema, folder in (("silver", SILVER), ("gold", GOLD)):
        tables = [r[0] for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = ?", [schema]).fetchall()]
        for t in tables:
            con.execute(f"COPY {schema}.{t} TO '{_p(folder / (t + '.parquet'))}' (FORMAT parquet)")
    con.execute("""CREATE OR REPLACE TABLE gold.pipeline_runs AS
                   SELECT now() AS finished_at""")


def run():
    if WAREHOUSE.exists():
        WAREHOUSE.unlink()
    con = connect()
    for name, fn in (("bronze", build_bronze), ("silver", build_silver), ("gold", build_gold)):
        t = time.time()
        fn(con)
        print(f"  {name:<7} done in {time.time() - t:.1f}s")
    export_parquet(con)
    print(con.execute("SELECT * FROM silver.data_quality").df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    run()
