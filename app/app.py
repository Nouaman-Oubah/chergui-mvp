"""Chergui Data Platform — MVP dashboard + AI copilot.  Run:  streamlit run app/app.py"""
from __future__ import annotations

import json
import re
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))


def _load_env_file(path: Path) -> None:
    """Read KEY=value lines from a local .env (kept out of git) without overriding real env vars."""
    import os
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = re.split(r"\s+#", v, maxsplit=1)[0]   # allow "KEY=value   # comment"
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env_file(PROJECT / ".env")
import openai  # noqa: E402
from chergui import assistant, assistant_openai  # noqa: E402
from chergui.config import WAREHOUSE, TODAY  # noqa: E402

st.set_page_config(page_title="Chergui · Data Platform", page_icon="🥛", layout="wide")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
STATUS = {"Haute": "#d03b3b", "Moyenne": "#fab219", "Basse": "#0ca30c"}

st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1400px;}
  [data-testid="stMetricValue"] {font-size: 1.6rem;}
  .demo-badge {display:inline-block; padding:2px 8px; border-radius:6px; background:#f0efec; color:#52514e; font-size:0.8rem;}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=600, show_spinner=False)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    with duckdb.connect(str(WAREHOUSE), read_only=True) as con:
        return con.execute(sql, list(params)).df()


def mad(x: float) -> str:
    if abs(x) >= 1e6:
        return f"{x / 1e6:,.1f} M MAD"
    if abs(x) >= 1e3:
        return f"{x / 1e3:,.0f} k MAD"
    return f"{x:,.0f} MAD"


def style(fig: go.Figure, height=320, legend=True) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=8, r=8, t=36, b=8),
                      font=dict(family="Inter, Segoe UI, sans-serif", color=INK2, size=12),
                      title_font=dict(color=INK, size=14), hovermode="x unified", showlegend=legend,
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, title=None))
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


if not WAREHOUSE.exists():
    st.error("Data lake introuvable. Lancez d'abord :  `python run_pipeline.py`")
    st.stop()


# ----------------------------------------------------------------------------- pages
def page_overview():
    st.title("Vue d'ensemble")
    st.markdown(f"<span class='demo-badge'>Données synthétiques · mises à jour au {TODAY:%d/%m/%Y}</span>",
                unsafe_allow_html=True)
    k = q("""
        WITH m AS (SELECT max(date) d FROM gold.daily_sales)
        SELECT
          sum(revenue_mad) FILTER (WHERE date > m.d - INTERVAL 365 DAY) AS rev12,
          sum(revenue_mad) FILTER (WHERE date > m.d - INTERVAL 730 DAY AND date <= m.d - INTERVAL 365 DAY) AS rev_prev12,
          sum(revenue_mad) FILTER (WHERE date > m.d - INTERVAL 28 DAY) AS rev28,
          sum(revenue_mad) FILTER (WHERE date > m.d - INTERVAL 393 DAY AND date <= m.d - INTERVAL 365 DAY) AS rev28_ly,
          sum(margin_mad) FILTER (WHERE date > m.d - INTERVAL 365 DAY) AS margin12
        FROM gold.daily_sales, m""").iloc[0]
    act = q("SELECT count(*) n FROM gold.customer_360 WHERE days_since_last_order <= 30").iloc[0, 0]
    exp = q("SELECT sum(expired_cost_mad_28d) FROM gold.stock_status").iloc[0, 0]
    dec = q("SELECT count(*) n, sum(impact_mad) s FROM gold.decisions WHERE priority='Haute'").iloc[0]
    c = st.columns(5)
    c[0].metric("CA 28 derniers jours", mad(k.rev28), f"{k.rev28 / k.rev28_ly - 1:+.1%} vs an dernier")
    c[1].metric("Marge brute 12 mois", mad(k.margin12), f"{k.margin12 / k.rev12:.1%} du CA", delta_color="off")
    c[2].metric("Clients actifs (30 j)", f"{act:,}")
    c[3].metric("Pertes péremption (28 j)", mad(exp), delta_color="off")
    c[4].metric("Actions prioritaires", f"{int(dec.n)}", f"{mad(dec.s)} d'impact estimé", delta_color="off")

    left, right = st.columns([3, 2])
    with left:
        m = q("""SELECT date_trunc('week', date)::DATE AS week, sum(revenue_mad) AS rev
                 FROM gold.daily_sales GROUP BY 1 ORDER BY 1""")
        m = m.iloc[1:-1]
        fig = go.Figure(go.Scatter(x=m.week, y=m.rev, mode="lines", line=dict(color=BLUE, width=2),
                                   hovertemplate="%{y:,.0f} MAD<extra>CA semaine</extra>"))
        for a, b, label in [("2025-03-01", "2025-03-30", "Ramadan"), ("2026-02-18", "2026-03-19", "Ramadan")]:
            fig.add_vrect(x0=a, x1=b, fillcolor="#f0efec", opacity=0.6, line_width=0, layer="below",
                          annotation_text=label, annotation_position="top left",
                          annotation_font=dict(size=11, color=INK2))
        fig.update_layout(title="Chiffre d'affaires hebdomadaire (MAD)")
        st.plotly_chart(style(fig, legend=False), use_container_width=True)
    with right:
        # like-for-like: 2026 year-to-date vs the same dates in 2025
        r = q("""WITH m AS (SELECT max(date) d FROM gold.daily_sales)
                 SELECT region, sum(revenue_mad) FILTER (WHERE year(date) = year(m.d)) AS rev,
                        sum(revenue_mad) FILTER (WHERE year(date) = year(m.d)) /
                        nullif(sum(revenue_mad) FILTER (WHERE year(date) = year(m.d) - 1
                                                        AND date <= m.d - INTERVAL 1 YEAR), 0) - 1 AS yoy
                 FROM gold.daily_sales, m GROUP BY region ORDER BY rev""")
        fig = go.Figure(go.Bar(x=r.rev, y=r.region, orientation="h", marker=dict(color=BLUE, cornerradius=4),
                               customdata=r.yoy, text=[f"{v:+.0%}" for v in r.yoy], textposition="outside",
                               textfont=dict(color=INK2, size=11),
                               hovertemplate="%{y}<br>%{x:,.0f} MAD<br>%{customdata:+.1%} vs N-1<extra></extra>"))
        fig.update_layout(title="CA 2026 à date par région (évolution vs même période 2025)", hovermode="closest")
        fig.update_xaxes(showgrid=True, gridcolor=GRID, range=[0, r.rev.max() * 1.15])
        st.plotly_chart(style(fig, legend=False), use_container_width=True)

    left, right = st.columns([2, 3])
    with left:
        d = q("""SELECT d.depot, d.city, d.lat, d.lon, sum(s.revenue_mad) rev FROM gold.daily_sales s
                 JOIN silver.depots d USING (depot) WHERE s.date > DATE '2026-11-27' - INTERVAL 365 DAY GROUP BY ALL""")
        fig = go.Figure(go.Scattergeo(lat=d.lat, lon=d.lon, text=d.city, mode="markers+text", textposition="top center",
                                      textfont=dict(size=10, color=INK2),
                                      marker=dict(size=(d.rev / d.rev.max()) ** 0.5 * 38 + 8, color=BLUE, opacity=0.75,
                                                  line=dict(color="white", width=2)),
                                      customdata=d.rev, hovertemplate="%{text}<br>%{customdata:,.0f} MAD (12 mois)<extra></extra>"))
        fig.update_geos(lataxis_range=[20.5, 36.5], lonaxis_range=[-18, 0], showcountries=True, countrycolor="#c9c8c2",
                        showland=True, landcolor="#f6f5f2", showocean=True, oceancolor="#eef4fb", showframe=False,
                        projection_type="mercator")
        fig.update_layout(title="Dépôts — taille = CA 12 mois", hovermode="closest")
        st.plotly_chart(style(fig, height=420, legend=False), use_container_width=True)
    with right:
        cat = q("""SELECT date_trunc('month', date)::DATE m, category, sum(revenue_mad) rev FROM gold.daily_sales
                   WHERE date >= DATE '2025-01-01' AND date < DATE '2026-11-01' GROUP BY ALL ORDER BY 1""")
        piv = cat.pivot(index="m", columns="category", values="rev").fillna(0)
        order = piv.sum().sort_values(ascending=False).index.tolist()
        palette = [BLUE, ORANGE, AQUA, "#eda100", "#e87ba4"]
        fig = go.Figure()
        for i, col in enumerate(order):
            fig.add_bar(x=piv.index, y=piv[col], name=col, marker=dict(color=palette[i], line=dict(color="white", width=1)),
                        hovertemplate=f"{col}: %{{y:,.0f}} MAD<extra></extra>")
        fig.update_layout(barmode="stack", title="CA mensuel par famille — l'effet Ramadan sur Lben & Raïb", bargap=0.15)
        st.plotly_chart(style(fig, height=420), use_container_width=True)


def page_lake():
    st.title("Data Lake — toutes les sources en un seul endroit")
    st.caption("Chaque région utilise un système différent. Le pipeline les lit tels quels, les nettoie, les relie aux "
               "référentiels clients/produits et publie des tables uniques.")
    st.graphviz_chart("""
    digraph {
      rankdir=LR; node [shape=box, style="rounded,filled", fontname="Segoe UI", fontsize=11, color="#c9c8c2", fillcolor="#ffffff"];
      subgraph cluster_src { label="Sources (raw)"; fontname="Segoe UI"; color="#e6e5e1";
        erp [label="ERP — Casablanca, Rabat\\nParquet"]; xl [label="Excel — Marrakech, Agadir, Errachidia\\n.xlsx saisis à la main"];
        pos [label="App POS — Fès, Oujda\\nJSON"]; csv [label="Legacy — Tanger, Béni Mellal, Laâyoune\\nCSV ; décimales virgule"];
        oth [label="WMS stock · Usines · CRM · Réclamations\\nFinance · Météo"]; }
      bronze [label="BRONZE\\nbrut + traçabilité", fillcolor="#f3e6d8"];
      silver [label="SILVER\\nschéma unifié, dédoublonné,\\ncodes clients/produits mappés", fillcolor="#e9edf2"];
      gold [label="GOLD\\nKPI · Client 360 · Stock", fillcolor="#fbf1cf"];
      ml [label="Modèles\\nprévision demande · churn", fillcolor="#e3f1ea"];
      dec [label="Moteur de décisions", fillcolor="#e3f1ea"];
      app [label="Tableaux de bord", fillcolor="#e9e7f8"]; ai [label="Copilot IA", fillcolor="#e9e7f8"];
      {erp xl pos csv oth} -> bronze -> silver -> gold -> ml -> dec -> app; gold -> app; gold -> ai; dec -> ai; }""")
    dq = q("SELECT * FROM silver.data_quality ORDER BY rows_received DESC")
    sysname = {"erp_parquet": "ERP (Parquet)", "excel": "Excel régional", "pos_json": "App POS (JSON)", "csv_fr": "CSV legacy"}
    dq["source_system"] = dq["source_system"].map(sysname)
    for c in ("first_date", "last_date"):
        dq[c] = pd.to_datetime(dq[c]).dt.date
    c = st.columns(4)
    c[0].metric("Fichiers ingérés", f"{int(dq.files.sum()) + 9:,}")
    c[1].metric("Lignes de vente reçues", f"{int(dq.rows_received.sum()):,}")
    c[2].metric("Doublons supprimés", f"{int(dq.duplicates_removed.sum()):,}")
    c[3].metric("Lignes en quarantaine", f"{int(dq.rows_quarantined.sum()):,}")
    st.subheader("Qualité des données par système source")
    st.dataframe(dq.rename(columns={"source_system": "Système", "files": "Fichiers", "rows_received": "Lignes reçues",
                                    "duplicates_removed": "Doublons", "rows_quarantined": "Quarantaine",
                                    "rows_loaded": "Chargées", "product_names_normalised": "Noms produits normalisés",
                                    "return_lines": "Retours", "first_date": "Du", "last_date": "Au"}),
                 hide_index=True, use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Exemple : désignations Excel normalisées")
        st.dataframe(q("""SELECT designation AS "Saisi dans Excel", count(*) AS lignes FROM bronze.excel_sales
                          GROUP BY 1 ORDER BY lower(trim(designation)), 2 DESC LIMIT 14"""), hide_index=True,
                     use_container_width=True)
    with right:
        st.subheader("Quarantaine (à corriger à la source)")
        st.dataframe(q("SELECT reason, depot, order_id, date, product_ref, qty, amount FROM silver.quarantine LIMIT 50"),
                     hide_index=True, use_container_width=True)
    st.subheader("Catalogue des tables")
    st.dataframe(q("""SELECT schema_name AS couche, table_name AS "table", estimated_size AS lignes, column_count AS colonnes
                      FROM duckdb_tables() WHERE schema_name IN ('bronze','silver','gold') ORDER BY 1, 2"""),
                 hide_index=True, use_container_width=True)


def page_forecast():
    st.title("Prévisions de demande — 28 jours")
    mm = q("SELECT * FROM gold.model_metrics_forecast").iloc[0]
    c = st.columns(4)
    c[0].metric("Erreur hebdo (dépôt × produit)", f"{mm.weekly_model_wape:.1%}",
                f"{(mm.weekly_model_wape - mm.weekly_naive_wape) * 100:+.1f} pts vs méthode naïve", delta_color="inverse")
    c[1].metric("Erreur nationale journalière", f"{mm.national_daily_wape:.1%}",
                f"{(mm.national_daily_wape - mm.national_daily_naive_wape) * 100:+.1f} pts vs naïve", delta_color="inverse")
    c[2].metric("Erreur journalière (dépôt × produit)", f"{mm.model_wape:.1%}",
                f"{(mm.model_wape - mm.naive_wape) * 100:+.1f} pts vs naïve", delta_color="inverse")
    c[3].metric("Période de test", f"{pd.Timestamp(mm.test_start):%d/%m} → {pd.Timestamp(mm.test_end):%d/%m}")
    st.caption("Modèle : gradient boosting (Poisson) sur historique, saisonnalité, Ramadan/Aïd, météo et tendances régionales. "
               "Erreur = WAPE sur 28 jours jamais vus par le modèle.")
    depots = q("SELECT depot, city FROM silver.depots ORDER BY city")
    prods = q("SELECT sku, name FROM silver.products ORDER BY category, name")
    a, b = st.columns(2)
    dep = a.selectbox("Dépôt", depots.depot, index=int((depots.depot == "CAS").idxmax()), format_func=lambda d: depots.set_index("depot").city[d])
    sku = b.selectbox("Produit", prods.sku, index=int((prods.sku == "LBN-1L").idxmax()), format_func=lambda s: prods.set_index("sku").name[s])
    h = q("""SELECT date, sum(units) u FROM gold.daily_sales WHERE depot=? AND sku=? AND date > DATE '2026-11-27' - INTERVAL 120 DAY
             GROUP BY 1 ORDER BY 1""", (dep, sku))
    f = q("SELECT * FROM gold.demand_forecast WHERE depot=? AND sku=? ORDER BY date", (dep, sku))
    bt = q("SELECT * FROM gold.forecast_backtest WHERE depot=? AND sku=? ORDER BY date", (dep, sku))
    fig = go.Figure()
    fig.add_scatter(x=pd.concat([f.date, f.date[::-1]]), y=pd.concat([f.upper, f.lower[::-1]]), fill="toself",
                    fillcolor="rgba(235,104,52,0.15)", line=dict(width=0), name="Intervalle 80%", hoverinfo="skip")
    fig.add_scatter(x=h.date, y=h.u, mode="lines", line=dict(color=BLUE, width=2), name="Ventes réelles",
                    hovertemplate="%{y:.0f} u.")
    fig.add_scatter(x=bt.date, y=bt.forecast_units, mode="lines", line=dict(color=ORANGE, width=2, dash="dot"),
                    name="Prévision (test)", hovertemplate="%{y:.0f} u.")
    fig.add_scatter(x=f.date, y=f.forecast_units, mode="lines", line=dict(color=ORANGE, width=2), name="Prévision",
                    hovertemplate="%{y:.0f} u.")
    fig.add_vline(x=pd.Timestamp(TODAY), line=dict(color=INK2, width=1, dash="dash"))
    fig.update_layout(title="Unités par jour")
    st.plotly_chart(style(fig, height=400), use_container_width=True)
    s = q("SELECT * FROM gold.stock_status WHERE depot=? AND sku=?", (dep, sku))
    if len(s):
        s = s.iloc[0]
        c = st.columns(4)
        c[0].metric("Stock actuel", f"{int(s.stock_on_hand):,} u.")
        c[1].metric("Prévision 7 j", f"{f.head(7).forecast_units.sum():,.0f} u.")
        c[2].metric("Ruptures (28 j)", f"{int(s.stockout_days_28d)} j")
        c[3].metric("Pertes péremption (28 j)", mad(s.expired_cost_mad_28d))


def page_decisions():
    st.title("Décisions recommandées")
    d = q("SELECT * FROM gold.decisions")
    c = st.columns(3)
    types = c[0].multiselect("Type", sorted(d.type.unique()))
    prio = c[1].multiselect("Priorité", ["Haute", "Moyenne"])
    owner = c[2].multiselect("Responsable", sorted(d.owner.unique()))
    if types: d = d[d.type.isin(types)]
    if prio: d = d[d.priority.isin(prio)]
    if owner: d = d[d.owner.isin(owner)]
    k = st.columns(3)
    k[0].metric("Actions", len(d)); k[1].metric("Priorité haute", int((d.priority == "Haute").sum()))
    k[2].metric("Impact estimé total", mad(d.impact_mad.sum()))
    by = d.groupby("type").impact_mad.sum().sort_values()
    fig = go.Figure(go.Bar(x=by.values, y=by.index, orientation="h", marker=dict(color=BLUE, cornerradius=4),
                           hovertemplate="%{y}: %{x:,.0f} MAD<extra></extra>"))
    fig.update_layout(title="Impact estimé par type d'action (MAD)", hovermode="closest")
    st.plotly_chart(style(fig, height=260, legend=False), use_container_width=True)
    show = d.copy()
    show["priority"] = show["priority"].map({"Haute": "🔴 Haute", "Moyenne": "🟠 Moyenne"})
    st.dataframe(show[["priority", "type", "entity", "action", "rationale", "impact_mad", "owner"]].rename(columns={
        "priority": "Priorité", "type": "Type", "entity": "Objet", "action": "Action", "rationale": "Pourquoi",
        "impact_mad": "Impact (MAD)", "owner": "Responsable"}), hide_index=True, use_container_width=True, height=520,
        column_config={"Impact (MAD)": st.column_config.NumberColumn(format="%d"),
                       "Action": st.column_config.TextColumn(width="large"),
                       "Pourquoi": st.column_config.TextColumn(width="large")})
    st.download_button("Exporter (CSV)", d.to_csv(index=False).encode("utf-8-sig"), "decisions_chergui.csv")


def page_customers():
    st.title("Client 360")
    risk = q("""SELECT c.customer_id, c.name, c.type, c.city, c.rep_name, s.churn_probability, s.drivers,
                       c.revenue_90d_mad, c.revenue_prev_90d_mad, c.days_since_last_order, c.outstanding_mad, c.days_overdue
                FROM gold.customer_360 c LEFT JOIN gold.churn_scores s USING (customer_id)
                ORDER BY (s.churn_probability >= 0.5) DESC NULLS LAST, s.churn_probability * c.revenue_total_mad DESC NULLS LAST""")
    st.subheader("Clients à risque de départ")
    st.dataframe(risk.head(25).rename(columns={"customer_id": "ID", "name": "Client", "type": "Type", "city": "Ville",
                                               "rep_name": "Commercial", "churn_probability": "Risque",
                                               "drivers": "Signaux", "revenue_90d_mad": "CA 90 j",
                                               "revenue_prev_90d_mad": "CA 90 j préc.",
                                               "days_since_last_order": "Jours sans commande",
                                               "outstanding_mad": "Encours", "days_overdue": "Retard (j)"}),
                 hide_index=True, use_container_width=True,
                 column_config={"Risque": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                "CA 90 j": st.column_config.NumberColumn(format="%d"),
                                "CA 90 j préc.": st.column_config.NumberColumn(format="%d"),
                                "Encours": st.column_config.NumberColumn(format="%d")})
    st.subheader("Fiche client")
    opts = risk.customer_id.tolist()
    labels = dict(zip(risk.customer_id, risk.customer_id + " · " + risk.name + " · " + risk.city))
    cid = st.selectbox("Choisir un client", opts, format_func=lambda x: labels[x])
    c = q("SELECT * FROM gold.customer_360 WHERE customer_id=?", (cid,)).iloc[0]
    k = st.columns(5)
    k[0].metric("CA total", mad(c.revenue_total_mad or 0))
    prev = c.revenue_prev_90d_mad or 0
    k[1].metric("CA 90 j", mad(c.revenue_90d_mad), f"{c.revenue_90d_mad / prev - 1:+.0%}" if prev else None)
    k[2].metric("Dernière commande", f"il y a {int(c.days_since_last_order)} j" if pd.notna(c.days_since_last_order) else "—")
    k[3].metric("Encours", mad(c.outstanding_mad), f"retard {int(c.days_overdue)} j" if c.days_overdue else None,
                delta_color="inverse")
    k[4].metric("Réclamations", int(c.feedback_count), f"{int(c.negative_feedback)} négatives", delta_color="off")
    left, right = st.columns([3, 2])
    with left:
        w = q("""SELECT date_trunc('week', date)::DATE w, sum(amount) rev FROM silver.sales_lines
                 WHERE customer_id=? AND NOT is_return GROUP BY 1 ORDER BY 1""", (cid,))
        fig = go.Figure(go.Scatter(x=w.w, y=w.rev, mode="lines", line=dict(color=BLUE, width=2),
                                   hovertemplate="%{y:,.0f} MAD<extra>semaine</extra>"))
        fig.update_layout(title=f"{c['name']} — {c.type}, {c.city} — CA hebdomadaire")
        st.plotly_chart(style(fig, legend=False), use_container_width=True)
    with right:
        mix = q("""SELECT p.name, sum(s.amount) rev FROM silver.sales_lines s JOIN silver.products p USING (sku)
                   WHERE customer_id=? AND date > DATE '2026-11-27' - INTERVAL 90 DAY GROUP BY 1 ORDER BY 2""", (cid,))
        fig = go.Figure(go.Bar(x=mix.rev, y=mix.name, orientation="h", marker=dict(color=BLUE, cornerradius=4),
                               hovertemplate="%{y}: %{x:,.0f} MAD<extra></extra>"))
        fig.update_layout(title="Mix produits (90 j)", hovermode="closest")
        st.plotly_chart(style(fig, legend=False), use_container_width=True)
    fb = q("SELECT date, channel, topic, sentiment, text FROM silver.feedback WHERE customer_id=? ORDER BY date DESC", (cid,))
    if len(fb):
        st.markdown("**Historique des retours client**")
        st.dataframe(fb, hide_index=True, use_container_width=True)


def page_copilot():
    st.title("Chergui Copilot")
    st.caption("Posez n'importe quelle question. Sur l'activité de Chergui, l'assistant interroge lui-même le data lake "
               "(SQL) et répond chiffres à l'appui. Français, darija, arabe ou anglais.")
    provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()
    compat = provider in assistant_openai.PROVIDERS   # nvidia / groq: OpenAI-compatible APIs
    if not compat:
        provider = "anthropic"
    online = assistant_openai.has_credentials(provider) if compat else assistant.has_credentials()
    if compat:
        st.caption(f"Moteur : {assistant_openai.label(provider)} · `{assistant_openai.model_name(provider)}`")
    else:
        st.caption(f"Moteur : Anthropic · `{assistant.MODEL}`")
    if st.session_state.get("provider") != provider:   # switching engine starts a fresh conversation
        st.session_state.provider = provider
        st.session_state.chat = []
        st.session_state.api_messages = assistant_openai.new_history() if compat else []
    examples = ["Pourquoi les ventes baissent à Marrakech ?", "Quels clients dois-je visiter en priorité cette semaine ?",
                "Chno kayn f Agadir had chhar ? 3lach l'clients kaychkiw ?",
                "Résume la situation de l'entreprise en 5 points pour le comité de direction.",
                "Écris un message WhatsApp poli pour relancer un client qui paie en retard."]
    if not online:
        key = assistant_openai.key_env(provider) if compat else "ANTHROPIC_API_KEY"
        st.warning(f"Mode hors ligne : `{key}` est vide. Ajoutez-la dans le fichier `.env` du projet puis relancez "
                   "l'application pour activer l'assistant IA. En attendant, essayez les questions préparées ci-dessous.")
        choice = st.radio("Questions préparées", list(assistant.PRESETS), index=None)
        if choice:
            st.dataframe(q(assistant.PRESETS[choice]), hide_index=True, use_container_width=True)
        return
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            for t in m.get("tools", []):
                with st.expander(f"🔎 {t['purpose'] or t['name']}"):
                    if t.get("sql"):
                        st.code(t["sql"], language="sql")
                    st.caption(t["preview"])
    cols = st.columns(len(examples))
    clicked = None
    for i, ex in enumerate(examples):
        if cols[i].button(ex, key=f"ex{i}", use_container_width=True):
            clicked = ex
    prompt = st.chat_input("Votre question…") or clicked
    if not prompt:
        return
    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        tools_log = []
        status = st.status("Analyse en cours…", expanded=False)

        def on_tool(name, args, out):
            purpose = args.get("purpose") or ("Lecture du schéma" if name == "describe_tables" else name)
            try:
                info = json.loads(out)
                preview = (f"{info.get('row_count', 0)} ligne(s)" if "rows" in info else f"Erreur : {info.get('error', '')[:200]}")
            except Exception:
                preview = out[:200]
            tools_log.append({"name": name, "purpose": purpose, "sql": args.get("sql"), "preview": preview})
            status.write(f"🔎 {purpose}")

        msgs = st.session_state.api_messages
        start = len(msgs)
        msgs.append({"role": "user", "content": prompt})
        errors = (openai.AuthenticationError, openai.RateLimitError, openai.APIStatusError, openai.APIConnectionError) \
            if compat else \
            (assistant.anthropic.AuthenticationError, assistant.anthropic.RateLimitError,
             assistant.anthropic.APIStatusError, assistant.anthropic.APIConnectionError)
        auth_err, rate_err, status_err, conn_err = errors
        try:
            if compat:
                answer, _ = assistant_openai.chat(msgs, provider, on_tool=on_tool)
            else:
                answer, _ = assistant.chat(msgs, on_tool=on_tool)
        except Exception as e:  # on any failure, drop this turn so the history stays valid
            del msgs[start:]
            if isinstance(e, auth_err):
                answer = "Clé API invalide ou expirée. Vérifiez le fichier `.env`."
            elif isinstance(e, rate_err):
                answer = "Limite de requêtes atteinte, réessayez dans un instant."
            elif isinstance(e, status_err):
                answer = f"Erreur de l'API ({e.status_code}) : {getattr(e, 'message', str(e))}"
            elif isinstance(e, conn_err):
                answer = "Impossible de joindre l'API (réseau)."
            else:
                raise
        status.update(label=f"Analyse terminée · {len(tools_log)} requête(s)", state="complete")
        st.markdown(answer)
    st.session_state.chat.append({"role": "assistant", "content": answer, "tools": tools_log})
    st.rerun()


nav = st.navigation([
    st.Page(page_overview, title="Vue d'ensemble", icon="📊", url_path="overview", default=True),
    st.Page(page_decisions, title="Décisions", icon="✅", url_path="decisions"),
    st.Page(page_forecast, title="Prévisions", icon="📈", url_path="forecast"),
    st.Page(page_customers, title="Client 360", icon="👥", url_path="customers"),
    st.Page(page_copilot, title="Copilot IA", icon="🤖", url_path="copilot"),
    st.Page(page_lake, title="Data Lake", icon="🗄️", url_path="lake"),
])
with st.sidebar:
    st.markdown("### 🥛 Chergui\n**Data Platform** · MVP")
    st.caption("Toutes les régions, toutes les sources, une seule vérité.")
nav.run()
