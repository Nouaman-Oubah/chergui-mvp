"""End-to-end refresh: generate sources -> lake (bronze/silver/gold) -> models -> decisions.

    python run_pipeline.py            # full run, regenerates synthetic sources
    python run_pipeline.py --no-gen   # keep existing raw files (e.g. after dropping in real exports)
"""
import sys
import time

from chergui import generate, lake, ml, decisions


def main():
    t0 = time.time()
    if "--no-gen" not in sys.argv:
        print("[1/4] Generating synthetic source files")
        generate.main()
    print("[2/4] Building the lake (bronze -> silver -> gold)")
    lake.run()
    con = lake.connect()
    print("[3/4] Training models")
    fm = ml.forecast_demand(con)
    print(f"  demand forecast  daily WAPE {fm['model_wape']:.1%} (naive {fm['naive_wape']:.1%}) | "
          f"weekly {fm['weekly_model_wape']:.1%} (naive {fm['weekly_naive_wape']:.1%}) | "
          f"national daily {fm['national_daily_wape']:.1%} (naive {fm['national_daily_naive_wape']:.1%})")
    cm = ml.churn_model(con)
    print(f"  churn model      AUC {cm['auc']:.3f}  (base churn rate {cm['base_rate']:.1%})")
    print("[4/4] Building decisions")
    d = decisions.build_decisions(con)
    print(d.groupby("type")["impact_mad"].agg(["count", "sum"]).to_string())
    lake.export_parquet(con)
    con.close()
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
