"""Decision engine: turns data + predictions into a ranked list of actions, each with
an estimated MAD impact, an owner and a plain explanation."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

LEAD_TIME_DAYS = 2      # plant -> depot
SERVICE_Z = 1.65        # ~95% service level


def _km(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def build_decisions(con) -> pd.DataFrame:
    stock = con.execute("""
        SELECT s.*, p.price_mad, p.cost_mad, p.category, d.city, d.lat, d.lon
        FROM gold.stock_status s JOIN silver.products p USING (sku) JOIN silver.depots d USING (depot)""").df()
    fc = con.execute("SELECT depot, sku, date, forecast_units, sigma FROM gold.demand_forecast ORDER BY date").df()
    fc["day"] = fc.groupby(["depot", "sku"]).cumcount()
    lead = fc[fc["day"] < LEAD_TIME_DAYS + 1].groupby(["depot", "sku"]).agg(
        need_lead=("forecast_units", "sum"), sigma=("sigma", "mean")).reset_index()
    stock = stock.merge(lead, on=["depot", "sku"])
    life = []
    for r in stock.itertuples():
        horizon = max(1, round(r.shelf_life_days * 0.35))  # stock on hand is already partly aged
        f = fc[(fc.depot == r.depot) & (fc.sku == r.sku) & (fc.day < min(horizon, 28))]["forecast_units"].sum()
        life.append(f * (horizon / max(1, min(horizon, 28))))
    stock["sellable_before_expiry"] = life
    stock["safety"] = SERVICE_Z * stock["sigma"].fillna(0) * math.sqrt(LEAD_TIME_DAYS + 1)
    stock["shortfall"] = np.maximum(0, stock["need_lead"] + stock["safety"] - stock["stock_on_hand"])
    stock["excess"] = np.where(stock["shelf_life_days"] <= 30,
                               np.maximum(0, stock["stock_on_hand"] - stock["sellable_before_expiry"]), 0)
    stock["daily_fc"] = stock["need_lead"] / (LEAD_TIME_DAYS + 1)
    stock["cover_days"] = stock["stock_on_hand"] / stock["daily_fc"].replace(0, np.nan)

    decisions = []
    # 1) Transfers: move excess fresh stock to depots that are about to run out
    for sku, g in stock.groupby("sku"):
        donors = [dict(r, _i=i) for i, r in g[g["excess"] > 20].sort_values("excess", ascending=False).iterrows()]
        takers = [dict(r, _i=i) for i, r in g[g["shortfall"] > 20].sort_values("shortfall", ascending=False).iterrows()]
        for t in takers:
            for d in donors:
                if d["excess"] <= 0 or t["shortfall"] <= 0:
                    continue
                km = _km((d["lat"], d["lon"]), (t["lat"], t["lon"]))
                if km > 750:
                    continue
                units = int(min(d["excess"], t["shortfall"]))
                transport = 0.25 * units * km / 100
                impact = units * t["cost_mad"] + units * (t["price_mad"] - t["cost_mad"]) - transport
                if units < 40 or impact < 300:
                    continue
                d["excess"] -= units; t["shortfall"] -= units
                decisions.append(dict(
                    type="Transfert de stock", priority="Haute" if t["cover_days"] < 1 else "Moyenne",
                    region=t["city"], entity=f"{sku} : {d['city']} → {t['city']}",
                    action=f"Transférer {units} unités de {d['product_name']} de {d['city']} vers {t['city']} ({km:.0f} km).",
                    rationale=(f"{d['city']} détient plus que ce qu'il pourra vendre avant péremption ; "
                               f"{t['city']} n'a que {t['cover_days']:.1f} jour(s) de couverture."),
                    impact_mad=round(impact), owner="Supply chain"))
        # what is left after transfers feeds the replenishment and expiry rules below
        for d in donors:
            stock.loc[d["_i"], "excess"] = d["excess"]
        for t in takers:
            stock.loc[t["_i"], "shortfall"] = t["shortfall"]

    # 2) Replenishment / stockout risk
    for r in stock[stock["shortfall"] > 0].itertuples():
        if r.cover_days >= LEAD_TIME_DAYS:
            continue
        units = int(math.ceil(r.shortfall))
        decisions.append(dict(
            type="Réapprovisionnement urgent", priority="Haute" if r.cover_days < 1 else "Moyenne",
            region=r.city, entity=f"{r.sku} @ {r.depot}",
            action=f"Commander {units} unités de {r.product_name} pour {r.city} (livraison J+{LEAD_TIME_DAYS}).",
            rationale=(f"Stock {int(r.stock_on_hand)} u. = {r.cover_days:.1f} j de couverture ; demande prévue "
                       f"{r.need_lead:.0f} u. sur {LEAD_TIME_DAYS + 1} j. {int(r.stockout_days_28d)} jour(s) de rupture sur 28 j."),
            impact_mad=round(min(units, r.need_lead) * (r.price_mad - r.cost_mad)), owner="Supply chain"))

    # 3) Expiry risk -> promotion
    for r in stock[stock["excess"] > 30].itertuples():
        units = int(r.excess)
        decisions.append(dict(
            type="Risque de péremption", priority="Moyenne" if units * r.cost_mad < 5000 else "Haute",
            region=r.city, entity=f"{r.sku} @ {r.depot}",
            action=f"Promotion flash -20% ou don sur {units} unités de {r.product_name} à {r.city}; réduire la cible de stock.",
            rationale=(f"Stock {int(r.stock_on_hand)} u. vs ~{r.sellable_before_expiry:.0f} u. vendables avant DLC "
                       f"({r.shelf_life_days} j). Pertes 28 j : {r.expired_cost_mad_28d:,.0f} MAD."),
            impact_mad=round(units * r.cost_mad * 0.6), owner="Commercial régional"))

    # 4) Customers at risk of churn
    cr = con.execute("""
        SELECT c.customer_id, c.name, c.type, c.city, c.rep_name, s.churn_probability, s.drivers, s.rev_365
        FROM gold.churn_scores s JOIN silver.customers c USING (customer_id)
        WHERE s.churn_probability >= 0.5 AND s.rev_365 > 5000 ORDER BY s.churn_probability * s.rev_365 DESC LIMIT 40""").df()
    for r in cr.itertuples():
        at_risk = r.churn_probability * r.rev_365
        decisions.append(dict(
            type="Client à risque", priority="Haute" if at_risk > 40000 else "Moyenne",
            region=r.city, entity=f"{r.customer_id} {r.name}",
            action=f"Visite de {r.rep_name} cette semaine + offre de fidélisation ({r.type}).",
            rationale=f"Score de risque {r.churn_probability:.0%} ; {r.drivers}.",
            impact_mad=round(at_risk * 0.5), owner="Force de vente"))

    # 5) Credit exposure
    cx = con.execute("""
        SELECT customer_id, name, city, outstanding_mad, credit_limit_mad, days_overdue
        FROM gold.customer_360 WHERE days_overdue >= 60 AND outstanding_mad > 0.4 * credit_limit_mad
        ORDER BY outstanding_mad DESC LIMIT 25""").df()
    for r in cx.itertuples():
        decisions.append(dict(
            type="Risque crédit", priority="Haute" if r.outstanding_mad > r.credit_limit_mad else "Moyenne",
            region=r.city, entity=f"{r.customer_id} {r.name}",
            action="Bloquer les nouvelles livraisons à crédit et planifier un recouvrement.",
            rationale=f"Encours {r.outstanding_mad:,.0f} MAD (plafond {r.credit_limit_mad:,.0f}), retard {r.days_overdue} j.",
            impact_mad=round(r.outstanding_mad * 0.3), owner="Finance"))

    # 6) Regional trend alerts: last 28 days vs same 28 days last year
    tr = con.execute("""
        WITH m AS (SELECT max(date) AS d FROM gold.daily_sales),
        cur AS (SELECT region, category, sum(revenue_mad) r FROM gold.daily_sales, m WHERE date > m.d - INTERVAL 28 DAY GROUP BY ALL),
        prev AS (SELECT region, category, sum(revenue_mad) r FROM gold.daily_sales, m
                 WHERE date > m.d - INTERVAL 393 DAY AND date <= m.d - INTERVAL 365 DAY GROUP BY ALL),
        fb AS (SELECT region, arg_max(topic, n) AS top_topic, sum(n) AS n_neg FROM (
                 SELECT region, topic, count(*) n FROM silver.feedback, m
                 WHERE sentiment = 'négatif' AND date > m.d - INTERVAL 90 DAY GROUP BY ALL) GROUP BY region)
        SELECT cur.region, cur.category, cur.r AS rev_now, prev.r AS rev_ly, cur.r / prev.r - 1 AS yoy,
               fb.top_topic, fb.n_neg
        FROM cur JOIN prev USING (region, category) LEFT JOIN fb USING (region)""").df()
    for r in tr.itertuples():
        if r.yoy <= -0.12:
            decisions.append(dict(
                type="Alerte tendance", priority="Haute" if r.yoy < -0.18 else "Moyenne",
                region=r.region, entity=f"{r.category} – {r.region}",
                action=(f"Analyser et contrer la baisse de {r.category} en {r.region} "
                        f"(réclamations dominantes : {r.top_topic})."),
                rationale=f"Ventes 28 j : {r.rev_now:,.0f} MAD, {r.yoy:+.0%} vs l'an dernier.",
                impact_mad=round((r.rev_ly - r.rev_now) * 13 * 0.3), owner="Direction commerciale"))
        elif r.yoy >= 0.25 and r.rev_now > 20000:
            decisions.append(dict(
                type="Opportunité de croissance", priority="Moyenne",
                region=r.region, entity=f"{r.category} – {r.region}",
                action=f"Renforcer capacité de livraison et référencement {r.category} en {r.region}.",
                rationale=f"Ventes 28 j : {r.rev_now:,.0f} MAD, {r.yoy:+.0%} vs l'an dernier.",
                impact_mad=round((r.rev_now - r.rev_ly) * 13 * 0.2), owner="Direction commerciale"))

    out = pd.DataFrame(decisions)
    out.insert(0, "decision_id", [f"DEC-{i + 1:04d}" for i in range(len(out))])
    out["priority_rank"] = out["priority"].map({"Haute": 0, "Moyenne": 1, "Basse": 2})
    out = out.sort_values(["priority_rank", "impact_mad"], ascending=[True, False]).drop(columns="priority_rank")
    con.register("dd", out)
    con.execute("CREATE OR REPLACE TABLE gold.decisions AS SELECT * FROM dd"); con.unregister("dd")
    return out
