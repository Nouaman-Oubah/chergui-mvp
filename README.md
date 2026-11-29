# Chergui Data Platform — MVP

One place for all of Chergui's data, from every region and every system. On top of it: forecasts,
ranked decisions, and an AI copilot that knows the business.

> **All data here is synthetic.** It's built to look like a national dairy distributor in Morocco
> (10 depots, 1,200 customers, 13 products, Jan 2025 → Nov 2026, ~1.1 M sales lines). It is not real
> Chergui data. Replace the generator with real exports to go live.

## Run it

```powershell
cd C:\Vanthal\chergui-mvp
pip install -r requirements.txt
python run_pipeline.py              # ~2 min: generate sources -> lake -> models -> decisions
streamlit run app/app.py            # opens http://localhost:8501
```

To enable the AI copilot, put your keys in `chergui-mvp\.env` (git ignores it) and pick an engine:

```
LLM_PROVIDER=groq              # or: nvidia, anthropic
GROQ_API_KEY=gsk_...           # free key from console.groq.com
GROQ_MODEL=qwen/qwen3.8-27b
ANTHROPIC_API_KEY=sk-ant-...   # Claude — needs credits at console.anthropic.com
NVIDIA_API_KEY=nvapi-...       # free key from build.nvidia.com
NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b
```

Restart the app after editing `.env`. If the chosen engine has no key, the Copilot page runs in
offline mode with preset questions.

## What's inside

| Layer | Folder / table | What it does |
|---|---|---|
| Sources (raw) | `lake/raw/` | Files exactly as each region's system exports them (see below) |
| Bronze | `bronze.*` | Raw rows loaded into DuckDB, with source file and ingest time |
| Silver | `silver.*`, `lake/silver/*.parquet` | One clean schema: customer and product codes mapped to master IDs, duplicates removed, bad rows quarantined, feedback tagged by topic and sentiment |
| Gold | `gold.*`, `lake/gold/*.parquet` | KPIs, Customer 360, stock status, forecasts, churn scores, decisions |
| App | `app/app.py` | Overview · Decisions · Forecasts · Customer 360 · AI Copilot · Data Lake |

Everything lives in one DuckDB file, `warehouse/chergui.duckdb`, and is mirrored as Parquet, so
Power BI, Python or Excel can read it too.

### The messy sources (on purpose)

| Region(s) | System | Format and quirks |
|---|---|---|
| Casablanca, Rabat | ERP | Monthly Parquet, English columns, returns as negative lines |
| Marrakech, Agadir, Errachidia | Excel typed by staff | `.xlsx`, French columns, `dd/mm/yyyy`, product **names** typed with varying case, accents and spacing |
| Fès, Oujda | Sales-force POS app | Nested JSON lines, epoch timestamps, short product refs |
| Tanger, Béni Mellal, Laâyoune | Legacy | `;` CSV, decimal comma, old article codes, duplicated rows, missing customer codes |
| All | WMS, plants, CRM, finance, weather | Daily stock CSV, production JSON, customer master, WhatsApp/phone feedback (FR / darija / AR), receivables, temperature |

### Predictions

- **Demand forecast:** 28 days ahead per depot × product. Gradient boosting (Poisson loss) using
  history, Ramadan/Eid, day of week, temperature and regional trend. Backtest on the last 28 days:
  about 15% weekly error per depot × product and under 9% at national daily level, better than a
  naive baseline in every view.
- **Churn risk:** score per customer, where churn means revenue drops more than 70% over the next
  60 days. Uses recency, order trend, complaints and late payments. Backtest AUC ≈ 0.78.

### Decisions (gold.decisions)

Each decision is a concrete action with an owner, a reason and an estimated MAD impact:
- stock transfers between depots
- urgent replenishment
- expiry-risk promotions
- customers to visit
- credit blocks
- regional decline alerts and growth opportunities

### Stories hidden in the data (good for a demo)

1. Ramadan: lben, raïb, jben and milk spike; cafés and restaurants drop.
2. Tanger grows fastest; Oriental (Oujda) declines.
3. Marrakech: from 15 Aug 2026 a competitor promotion pushes lben and yogurts down, and price complaints rise.
4. Agadir: delivery disruption in Sep–Oct 2026 leads to stockouts and "late delivery" complaints.
5. Laâyoune and Errachidia overstock fresh products and lose the most to expiry.
6. A few dozen customers are fading away right now; the churn model should catch them.

Try asking the copilot: *"Pourquoi les ventes de yaourts baissent à Marrakech ?"* or
*"Chno kayn f Agadir ?"*

## The AI copilot

You can ask the copilot anything. For questions about Chergui, it uses two tools,
`describe_tables` and a read-only `run_sql`: the model writes its own queries against the lake,
reads the results and answers with numbers and recommendations. Every query it ran is shown under
the answer. For general questions (writing, explanations, code, advice) it answers from its own
knowledge, without SQL. It replies in the user's language: French, Darija, Arabic or English.

Safeguards:
- The DuckDB connection is opened read-only.
- Only single `SELECT`/`WITH` statements are allowed.
- Results are capped at 200 rows.

### Engines

| `LLM_PROVIDER` | File | Model | Notes |
|---|---|---|---|
| `anthropic` | `chergui/assistant.py` | Claude Opus 5.5 | Best quality, especially on Darija and multi-step analysis. Paid API credits. |
| `groq` | `chergui/assistant_openai.py` | `qwen/qwen3.8-27b` (set `GROQ_MODEL`) | Free key from console.groq.com. The free tier allows about 7,000 tokens per minute, so the app waits and retries, and trims older query results: simple questions take seconds, multi-step analyses 1–5 minutes. In tests `openai/gpt-oss-120b` invented explanations, so Qwen is the default. |
| `nvidia` | `chergui/assistant_openai.py` | `nvidia/nemotron-3-ultra-550b-a55b` (set `NVIDIA_MODEL`) | Free trial credits from build.nvidia.com. Rate-limited, and the free queue can be slow. |

All engines use the same instructions and the same read-only SQL tools. Groq and NVIDIA share
one module because both APIs are OpenAI-compatible. Switching is one line in `.env` (or in the
app's Secrets on Streamlit Cloud). Free models are less reliable than Claude: check their figures,
especially totals and period comparisons. The OpenAI-compatible backend streams responses because, on this machine, long non-streamed requests
crashed Python once DuckDB was loaded. NVIDIA also retires models from time to time (Llama 3.3 70B
now returns HTTP 410). If that happens, pick another model from build.nvidia.com that supports tool
calling and update `NVIDIA_MODEL`.

Note: query results (customer names, amounts) are sent to the chosen provider (Anthropic, Groq or
NVIDIA). For real customer data, check this against Law 09-08 / CNDP requirements before production.

## Going from MVP to production

- Replace `chergui/generate.py` with connectors to the real systems: ERP extracts, a shared Excel
  folder, the POS API, SFTP for legacy CSV. Then run `python run_pipeline.py --no-gen`.
- Schedule the pipeline daily, for example with Windows Task Scheduler, Airflow or Dagster.
- When volume grows, move storage to object storage (S3/MinIO, hosted in Morocco if required) with
  Iceberg/Delta tables. DuckDB can still query it, or use Spark/Databricks.
- Add users and roles (regional managers see their region) and log copilot questions.
