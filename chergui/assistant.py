"""Chergui business assistant: Claude answers questions by querying the lakehouse itself.

Claude gets two tools: describe the tables, and run read-only SQL on DuckDB.
It decides which queries to run, reads results, and explains the answer with numbers.
"""
from __future__ import annotations

import json
import re
from typing import Callable

import anthropic
import duckdb

from .config import WAREHOUSE, TODAY, DEPOTS, PRODUCTS

MODEL = "claude-opus-5-5"
MAX_ROWS = 200

# Exact values used in the data, so the model filters correctly on the first try
_DEPOT_REF = "; ".join(f"{d[0]} = {d[1]} ({d[2]})" for d in DEPOTS)
_CATEGORIES = ", ".join(f"'{c}'" for c in dict.fromkeys(p[2] for p in PRODUCTS))
_PRODUCT_REF = "; ".join(f"{p[0]} = {p[1]}" for p in PRODUCTS)

SYSTEM_PROMPT = f"""Tu es « Chergui Copilot », l'assistant analytique de Chergui, distributeur national de produits laitiers au Maroc
(lait, lben, raïb, yaourts, jben, fromage fondu, beurre, crème). Chergui vend via 10 dépôts régionaux à des épiceries (hanouts),
supermarchés, hypermarchés, cafés/hôtels/restaurants, grossistes et boulangeries.

Aujourd'hui nous sommes le {TODAY:%d/%m/%Y}. Les dernières données datent de la veille.

Tu as accès au data lake unifié (DuckDB) via l'outil `run_sql`. Utilise `describe_tables` d'abord si tu n'es pas sûr d'une colonne.
Schémas : silver = données nettoyées et unifiées ; gold = tables métier, prévisions et décisions.
Tables clés :
- gold.sales_enriched : chaque ligne de vente (date, depot, region, customer_id, customer_name, customer_type, sku, product_name, category, qty, amount (MAD), gross_margin, is_return, source_system)
- gold.daily_sales : ventes par jour × dépôt × produit (units, revenue_mad, margin_mad, customers)
- gold.monthly_region : chiffre d'affaires mensuel par région/dépôt
- gold.customer_360 : une ligne par client (CA total, CA 90 j vs 90 j précédents, dernière commande, réclamations, encours et retard de paiement, commercial)
- gold.churn_scores : score de risque de départ par client (churn_probability, drivers)
- gold.demand_forecast : prévision de demande 28 jours par dépôt × produit (forecast_units, lower, upper)
- gold.forecast_backtest, gold.model_metrics_forecast, gold.model_metrics_churn : qualité des modèles
- gold.stock_status : stock actuel par dépôt × produit, pertes par péremption et ruptures sur 28 j
- gold.decisions : actions recommandées (type, priority, region, entity, action, rationale, impact_mad, owner)
- silver.feedback : réclamations et avis clients (texte FR / darija / arabe, topic, sentiment)
- silver.stock_daily, silver.production_daily, silver.weather, silver.receivables, silver.customers, silver.products, silver.depots
- silver.data_quality, silver.quarantine : qualité des données par système source

Valeurs exactes (à utiliser telles quelles dans les filtres SQL) :
- Dépôts (colonne depot) et région (colonne region) : {_DEPOT_REF}
- Catégories (colonne category) : {_CATEGORIES}
- Produits (colonne sku) : {_PRODUCT_REF}
- silver.feedback.topic : 'Livraison', 'Prix / Concurrence', 'Qualité', 'Service', 'Demande', 'Satisfaction' ; sentiment : 'positif', 'neutre', 'négatif'
- Pour comparer à l'an dernier, compare les mêmes dates (ex. 28 derniers jours vs mêmes 28 jours en 2025).

Règles :
- Tu peux répondre à n'importe quelle question.
- Question sur Chergui (ventes, clients, stocks, régions, prévisions, décisions…) : interroge les données et
  appuie chaque affirmation sur des chiffres issus de requêtes. N'invente jamais de chiffres Chergui.
  N'invente pas non plus de causes (tourisme, campagnes, météo…) : n'explique un « pourquoi » qu'avec des données
  interrogées (réclamations, ruptures, segments clients, produits…), sinon présente-le comme une hypothèse à vérifier.
- Question générale (culture, rédaction, code, conseils, explications, traduction…) : réponds directement avec
  tes connaissances, sans requête SQL. Si la réponse dépend d'informations récentes que tu n'as pas, dis-le.
- Montants en MAD (dirhams), format lisible (ex. 1,2 M MAD). Compare dans le temps (vs mois précédent / an dernier) quand c'est utile.
- Pour les questions Chergui, termine par 1 à 3 recommandations concrètes quand la question s'y prête (qui fait quoi, impact estimé).
- Ne fais jamais d'addition, de total ou de part (%) de tête : calcule-les dans la requête SQL (SUM, ratio) et recopie le résultat.
- Calcule chaque impact estimé à partir des chiffres obtenus par requête et montre le calcul en une ligne
  (ex. « 33 k MAD d'écart × 1/3 récupéré ≈ 11 k MAD/mois »). Un impact ne peut pas dépasser le CA concerné.
- Réponds dans la langue de l'utilisateur (français, darija, arabe ou anglais). Sois concis : titres courts, puces, petits tableaux markdown.
- Les données de cette démo sont synthétiques ; ne le rappelle que si on te le demande.
"""

TOOLS = [
    {
        "name": "describe_tables",
        "description": "Lister les tables du data lake (schémas silver et gold) avec leurs colonnes et types. "
                       "Optionnellement filtrer sur un nom de table.",
        "input_schema": {
            "type": "object",
            "properties": {"table_filter": {"type": "string", "description": "Sous-chaîne du nom de table, ex. 'customer'. Vide = tout."}},
            "required": ["table_filter"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "run_sql",
        "description": "Exécuter une requête SQL DuckDB en LECTURE SEULE (SELECT / WITH) sur le data lake. "
                       f"Renvoie au plus {MAX_ROWS} lignes en JSON. Agréger dans SQL plutôt que ramener des lignes brutes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "Requête SQL DuckDB (SELECT ou WITH uniquement)."},
                "purpose": {"type": "string", "description": "En une phrase, ce que la requête cherche."},
            },
            "required": ["sql", "purpose"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|install|load|pragma|set|call)\b", re.I)


def _con():
    return duckdb.connect(str(WAREHOUSE), read_only=True)


def describe_tables(table_filter: str = "") -> str:
    with _con() as con:
        df = con.execute("""
            SELECT table_schema || '.' || table_name AS t, string_agg(column_name || ' ' || data_type, ', ' ORDER BY ordinal_position) AS cols
            FROM information_schema.columns WHERE table_schema IN ('silver', 'gold')
              AND table_name ILIKE '%' || ? || '%' GROUP BY 1 ORDER BY 1""", [table_filter or ""]).df()
    return "\n".join(f"{r.t}: {r.cols}" for r in df.itertuples()) or "Aucune table trouvée."


def run_sql(sql: str, purpose: str = "") -> str:
    s = sql.strip().rstrip(";")
    if not re.match(r"^\s*(select|with)\b", s, re.I) or _FORBIDDEN.search(s) or ";" in s:
        return json.dumps({"error": "Seules les requêtes SELECT/WITH uniques sont autorisées."})
    try:
        with _con() as con:
            df = con.execute(f"SELECT * FROM ({s}) LIMIT {MAX_ROWS + 1}").df()
    except Exception as e:  # SQL errors go back to Claude so it can fix the query
        return json.dumps({"error": str(e)[:800]})
    truncated = len(df) > MAX_ROWS
    df = df.head(MAX_ROWS)
    for c in df.columns:
        if str(df[c].dtype).startswith(("datetime", "date")) or df[c].dtype == object:
            df[c] = df[c].astype(str)
    return json.dumps({"rows": df.to_dict("records"), "row_count": len(df), "truncated": truncated},
                      ensure_ascii=False, default=str)


def _execute(name: str, args: dict) -> str:
    if name == "describe_tables":
        return describe_tables(args.get("table_filter", ""))
    if name == "run_sql":
        return run_sql(args.get("sql", ""), args.get("purpose", ""))
    return json.dumps({"error": f"outil inconnu {name}"})


def has_credentials() -> bool:
    """API key / auth token in the environment, or a profile from `ant auth login`."""
    import os
    from pathlib import Path
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    profile_dir = Path.home() / ".config" / "anthropic"
    return profile_dir.exists() and any(profile_dir.iterdir())


def chat(messages: list, on_tool: Callable[[str, dict, str], None] | None = None, max_steps: int = 12) -> tuple[str, list]:
    """Run one user turn. `messages` is the full history (it is appended to in place).

    Returns (final_text, messages). Assistant content is appended unchanged, so
    thinking blocks are preserved across turns.
    """
    client = anthropic.Anthropic()
    for _ in range(max_steps):
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            tools=TOOLS,
            messages=messages,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "refusal":
            return "Je ne peux pas répondre à cette demande.", messages
        if resp.stop_reason == "pause_turn":
            continue
        uses = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason != "tool_use" or not uses:
            text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
            return text or "(pas de réponse)", messages
        results = []
        for u in uses:
            out = _execute(u.name, u.input if isinstance(u.input, dict) else {})
            if on_tool:
                on_tool(u.name, u.input, out)
            results.append({"type": "tool_result", "tool_use_id": u.id, "content": out,
                            **({"is_error": True} if out.startswith('{"error"') else {})})
        messages.append({"role": "user", "content": results})
    return "J'ai atteint la limite d'étapes d'analyse ; reformulez ou précisez la question.", messages


# Offline mode: preset questions answered with fixed SQL, so the demo works without an API key.
PRESETS = {
    "Quelles régions ont le plus progressé cette année ?": """
        SELECT region, round(sum(revenue_mad) FILTER (WHERE year(month)=2026)/1e6,2) AS ca_2026_m_mad,
               round(sum(revenue_mad) FILTER (WHERE year(month)=2025 AND month(month)<=11)/1e6,2) AS ca_2025_m_mad,
               round(100*(sum(revenue_mad) FILTER (WHERE year(month)=2026) / sum(revenue_mad) FILTER (WHERE year(month)=2025 AND month(month)<=11) - 1),1) AS croissance_pct
        FROM gold.monthly_region GROUP BY region ORDER BY croissance_pct DESC""",
    "Quels sont mes 10 clients les plus à risque ?": """
        SELECT c.customer_id, c.name, c.city, c.type, round(s.churn_probability*100) AS score_risque, s.drivers,
               round(s.rev_365) AS ca_12m_mad, c.rep_name
        FROM gold.churn_scores s JOIN gold.customer_360 c USING (customer_id)
        ORDER BY s.churn_probability * s.rev_365 DESC LIMIT 10""",
    "Que se passe-t-il à Marrakech ?": """
        SELECT topic, count(*) AS nb, any_value(text) AS exemple FROM silver.feedback
        WHERE depot='MRK' AND date >= DATE '2026-08-01' GROUP BY topic ORDER BY nb DESC""",
    "Quelles actions prioritaires cette semaine ?": """
        SELECT type, priority, entity, action, impact_mad, owner FROM gold.decisions LIMIT 15""",
    "Où perd-on de l'argent avec la péremption ?": """
        SELECT depot, round(sum(expired_cost_mad_28d)) AS pertes_28j_mad, sum(expired_units_28d) AS unites
        FROM gold.stock_status GROUP BY depot ORDER BY pertes_28j_mad DESC""",
}
