"""Predictions: 28-day demand forecast per depot x product, and customer churn risk.

Both use gradient-boosted trees (scikit-learn HistGradientBoosting): fast, strong on
tabular data, no GPU, easy to explain. Each model is backtested on data it never saw.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from .config import END, TODAY, RAMADAN, EID_ADHA

HORIZON = 28
# Next Ramadan / Eid (approx.) so the model can see them in future dates
FUTURE_RAMADAN = RAMADAN + [(dt.date(2027, 2, 8), dt.date(2027, 3, 9))]
FUTURE_EID = EID_ADHA + [dt.date(2027, 5, 16)]


def _calendar(dates: pd.Series) -> pd.DataFrame:
    d = pd.to_datetime(dates)
    ram = np.zeros(len(d), dtype=int)
    for a, b in FUTURE_RAMADAN:
        ram |= ((d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))).values
    eid = np.zeros(len(d), dtype=int)
    for e in FUTURE_EID:
        eid |= ((d >= pd.Timestamp(e) - pd.Timedelta(days=1)) & (d <= pd.Timestamp(e) + pd.Timedelta(days=2))).values
    doy = d.dt.dayofyear.values
    return pd.DataFrame({"dow": d.dt.dayofweek.values, "month": d.dt.month.values,
                         "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
                         "ramadan": ram, "eid": eid}, index=dates.index)


def _demand_frame(con) -> tuple[pd.DataFrame, list[str], list[str]]:
    hist = con.execute("SELECT date, depot, sku, sum(units) AS units FROM gold.daily_sales GROUP BY ALL").df()
    depots = sorted(hist["depot"].unique()); skus = sorted(hist["sku"].unique())
    all_dates = pd.date_range(hist["date"].min(), pd.Timestamp(TODAY) + pd.Timedelta(days=HORIZON - 1))
    idx = pd.MultiIndex.from_product([depots, skus, all_dates], names=["depot", "sku", "date"])
    df = hist.set_index(["depot", "sku", "date"]).reindex(idx).reset_index()
    df.loc[df["date"] <= pd.Timestamp(END), "units"] = df.loc[df["date"] <= pd.Timestamp(END), "units"].fillna(0)
    w = con.execute("SELECT date, depot, tmax_c FROM silver.weather").df()
    w["date"] = pd.to_datetime(w["date"])
    # future temperature = same day last year (a simple climatology)
    fut = w[w["date"] > pd.Timestamp(END) - pd.Timedelta(days=365)].copy()
    fut["date"] = fut["date"] + pd.Timedelta(days=364)
    w = pd.concat([w, fut[fut["date"] > pd.Timestamp(END)]]).drop_duplicates(["date", "depot"])
    df = df.merge(w, on=["date", "depot"], how="left")
    df = df.sort_values(["depot", "sku", "date"]).reset_index(drop=True)
    g = df.groupby(["depot", "sku"])["units"]
    for lag in (28, 35, 42, 49, 56, 364):
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(HORIZON)
    grp = [df["depot"], df["sku"]]
    for win in (7, 28, 91):
        df[f"roll{win}"] = shifted.groupby(grp).transform(lambda s: s.rolling(win, min_periods=1).mean())
    df["roll28_std"] = shifted.groupby(grp).transform(lambda s: s.rolling(28, min_periods=2).std())
    df = pd.concat([df, _calendar(df["date"])], axis=1)
    df["depot_c"] = df["depot"].astype("category").cat.codes
    df["sku_c"] = df["sku"].astype("category").cat.codes
    feats = ["lag_28", "lag_35", "lag_42", "lag_49", "lag_56", "lag_364", "roll7", "roll28", "roll91",
             "roll28_std", "tmax_c", "dow", "month", "doy_sin", "doy_cos", "ramadan", "eid", "depot_c", "sku_c"]
    return df, feats, ["depot_c", "sku_c", "dow"]


def _gbr(cat_idx):
    return HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.06,
                                         max_leaf_nodes=48, categorical_features=cat_idx, random_state=0)


def forecast_demand(con) -> dict:
    df, feats, cats = _demand_frame(con)
    cat_idx = [feats.index(c) for c in cats]
    known = df[df["date"] <= pd.Timestamp(END)].dropna(subset=["roll28"])
    known = known[known["date"] >= known["date"].min() + pd.Timedelta(days=60)]

    # Backtest: train before the last 28 days, predict them, compare with a naive baseline
    cutoff = pd.Timestamp(END) - pd.Timedelta(days=HORIZON)
    tr, te = known[known["date"] <= cutoff], known[known["date"] > cutoff].copy()
    m = _gbr(cat_idx).fit(tr[feats], tr["units"])
    te["pred"] = m.predict(te[feats])
    te["naive"] = te["roll28"]
    wape = lambda y, p: float(np.abs(y - p).sum() / max(y.sum(), 1))
    wk = te.assign(week=te["date"].dt.to_period("W")).groupby(["depot", "sku", "week"])[["units", "pred", "naive"]].sum()
    nat = te.groupby("date")[["units", "pred", "naive"]].sum()
    metrics = {"model_wape": wape(te["units"], te["pred"]), "naive_wape": wape(te["units"], te["naive"]),
               "weekly_model_wape": wape(wk["units"], wk["pred"]), "weekly_naive_wape": wape(wk["units"], wk["naive"]),
               "national_daily_wape": wape(nat["units"], nat["pred"]),
               "national_daily_naive_wape": wape(nat["units"], nat["naive"]),
               "test_start": str((cutoff + pd.Timedelta(days=1)).date()), "test_end": str(END),
               "train_rows": len(tr), "test_rows": len(te)}
    resid = te.assign(err=te["units"] - te["pred"]).groupby(["depot", "sku"])["err"].std().rename("sigma")
    bt = te[["date", "depot", "sku", "units", "pred", "naive"]].rename(columns={"pred": "forecast_units"})

    # Final model on all history, forecast the next 28 days
    m = _gbr(cat_idx).fit(known[feats], known["units"])
    fut = df[df["date"] >= pd.Timestamp(TODAY)].copy()
    fut["forecast_units"] = m.predict(fut[feats])
    fut = fut.merge(resid, on=["depot", "sku"], how="left")
    fut["sigma"] = fut["sigma"].fillna(fut["forecast_units"] ** 0.5)
    fut["lower"] = np.maximum(0, fut["forecast_units"] - 1.28 * fut["sigma"])
    fut["upper"] = fut["forecast_units"] + 1.28 * fut["sigma"]
    out = fut[["date", "depot", "sku", "forecast_units", "lower", "upper", "sigma"]].copy()
    for c in ("forecast_units", "lower", "upper", "sigma"):
        out[c] = out[c].round(1)

    con.register("fc", out); con.register("bt", bt)
    con.execute("CREATE OR REPLACE TABLE gold.demand_forecast AS SELECT CAST(date AS DATE) AS date, * EXCLUDE (date) FROM fc")
    con.execute("CREATE OR REPLACE TABLE gold.forecast_backtest AS SELECT CAST(date AS DATE) AS date, * EXCLUDE (date) FROM bt")
    con.unregister("fc"); con.unregister("bt")
    con.register("mm", pd.DataFrame([metrics]))
    con.execute("CREATE OR REPLACE TABLE gold.model_metrics_forecast AS SELECT * FROM mm"); con.unregister("mm")
    return metrics


CHURN_WINDOW = 60  # "churn" = revenue in the next 60 days falls below 30% of the previous 60 days


def _churn_features(con, snap: pd.Timestamp) -> pd.DataFrame:
    q = """
    WITH o AS (
        SELECT customer_id, date, sum(amount) AS amt FROM silver.sales_lines
        WHERE NOT is_return AND date < $snap GROUP BY ALL
    )
    SELECT c.customer_id, c.type, c.depot,
        datediff('day', max(o.date), $snap) AS recency,
        count(*) FILTER (WHERE o.date >= $snap - INTERVAL 30 DAY) AS orders_30,
        count(*) FILTER (WHERE o.date >= $snap - INTERVAL 90 DAY) AS orders_90,
        coalesce(sum(o.amt) FILTER (WHERE o.date >= $snap - INTERVAL 30 DAY), 0) AS rev_30,
        coalesce(sum(o.amt) FILTER (WHERE o.date >= $snap - INTERVAL 90 DAY AND o.date < $snap - INTERVAL 30 DAY), 0) AS rev_31_90,
        coalesce(sum(o.amt) FILTER (WHERE o.date >= $snap - INTERVAL 365 DAY), 0) AS rev_365,
        datediff('day', min(o.date), $snap) AS tenure,
        (SELECT count(*) FROM silver.feedback f WHERE f.customer_id = c.customer_id
            AND f.sentiment = 'négatif' AND f.date >= $snap - INTERVAL 90 DAY AND f.date < $snap) AS neg_fb_90,
        coalesce((SELECT arg_max(days_overdue, snapshot_date) FROM silver.receivables r
            WHERE r.customer_id = c.customer_id AND r.snapshot_date < $snap), 0) AS days_overdue
    FROM silver.customers c JOIN o USING (customer_id)
    GROUP BY ALL
    """
    f = con.execute(q, {"snap": snap.date()}).df()
    f["trend"] = (f["rev_30"] / 30) / (f["rev_31_90"] / 60 + 1e-6)
    f["trend"] = f["trend"].clip(0, 5)
    f["snapshot"] = snap
    return f[f["recency"] <= 30]   # only customers still active at the snapshot


def _churn_labels(con, f: pd.DataFrame, snap: pd.Timestamp) -> pd.Series:
    w = pd.Timedelta(days=CHURN_WINDOW)
    rev = con.execute("""SELECT customer_id,
                            sum(amount) FILTER (WHERE date >= $s AND date < $e) AS nxt,
                            sum(amount) FILTER (WHERE date >= $p AND date < $s) AS prv
                         FROM silver.sales_lines WHERE NOT is_return GROUP BY customer_id""",
                      {"s": snap.date(), "e": (snap + w).date(), "p": (snap - w).date()}).df().set_index("customer_id")
    r = rev.reindex(f["customer_id"]).fillna(0)
    return ((r["nxt"] < 0.3 * r["prv"]) | (r["nxt"] == 0)).astype(int).values


CHURN_FEATS = ["recency", "orders_30", "orders_90", "rev_30", "rev_31_90", "rev_365", "tenure",
               "neg_fb_90", "days_overdue", "trend", "type_c", "depot_c"]


def churn_model(con) -> dict:
    snaps = pd.date_range("2025-05-01", pd.Timestamp(END) - pd.Timedelta(days=CHURN_WINDOW), freq="MS")
    frames = []
    for s in snaps:
        f = _churn_features(con, s)
        f["churned"] = _churn_labels(con, f, s)
        frames.append(f)
    data = pd.concat(frames, ignore_index=True)
    cur = _churn_features(con, pd.Timestamp(TODAY))
    types = sorted(set(data["type"]) | set(cur["type"])); deps = sorted(set(data["depot"]) | set(cur["depot"]))
    for d in (data, cur):
        d["type_c"] = d["type"].map({t: i for i, t in enumerate(types)})
        d["depot_c"] = d["depot"].map({t: i for i, t in enumerate(deps)})
    cat_idx = [CHURN_FEATS.index("type_c"), CHURN_FEATS.index("depot_c")]
    test_from = snaps[-2]
    tr, te = data[data["snapshot"] < test_from], data[data["snapshot"] >= test_from]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=cat_idx,
                                         class_weight="balanced", random_state=0)
    clf.fit(tr[CHURN_FEATS], tr["churned"])
    auc = float(roc_auc_score(te["churned"], clf.predict_proba(te[CHURN_FEATS])[:, 1])) if te["churned"].nunique() > 1 else None
    clf.fit(data[CHURN_FEATS], data["churned"])
    cur["churn_probability"] = clf.predict_proba(cur[CHURN_FEATS])[:, 1].round(3)
    # plain-language drivers, used by the dashboard and the assistant
    def reasons(r):
        out = []
        if r.trend < 0.6: out.append(f"commandes en baisse ({(1 - r.trend) * 100:.0f}% vs 2 mois précédents)")
        if r.recency > 10: out.append(f"aucune commande depuis {int(r.recency)} jours")
        if r.neg_fb_90 > 0: out.append(f"{int(r.neg_fb_90)} réclamation(s) en 90 j")
        if r.days_overdue > 45: out.append(f"retard de paiement {int(r.days_overdue)} j")
        return "; ".join(out) or "signaux faibles"
    cur["drivers"] = cur.apply(reasons, axis=1)
    out = cur[["customer_id", "churn_probability", "drivers", "recency", "orders_30", "rev_30", "rev_365", "trend",
               "neg_fb_90", "days_overdue"]]
    con.register("cs", out)
    con.execute("CREATE OR REPLACE TABLE gold.churn_scores AS SELECT * FROM cs"); con.unregister("cs")
    metrics = {"auc": auc, "train_rows": len(tr), "test_rows": len(te), "base_rate": float(data["churned"].mean()),
               "window_days": CHURN_WINDOW}
    con.register("mm", pd.DataFrame([metrics]))
    con.execute("CREATE OR REPLACE TABLE gold.model_metrics_churn AS SELECT * FROM mm"); con.unregister("mm")
    return metrics
