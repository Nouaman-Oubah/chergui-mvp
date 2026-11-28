"""Shared configuration for the Chergui MVP.

All data is SYNTHETIC. It's built to look like a national dairy distributor
in Morocco, but no number here is real.
"""
from pathlib import Path
import datetime as dt

ROOT = Path(__file__).resolve().parent.parent
LAKE = ROOT / "lake"
RAW = LAKE / "raw"          # landing zone: files exactly as the sources send them
BRONZE = LAKE / "bronze"    # raw rows converted to parquet + lineage columns
SILVER = LAKE / "silver"    # cleaned, unified schema
GOLD = LAKE / "gold"        # business-ready aggregates, forecasts, decisions
WAREHOUSE = ROOT / "warehouse" / "chergui.duckdb"

START = dt.date(2025, 1, 1)
END = dt.date(2026, 11, 27)       # "yesterday" — last day with data
TODAY = END + dt.timedelta(days=1)
SEED = 42

# code, city, region, lat, lon, source system, region share of demand, yearly trend
DEPOTS = [
    ("CAS", "Casablanca", "Casablanca-Settat", 33.57, -7.59, "erp_parquet", 0.27, 0.06),
    ("RBA", "Rabat", "Rabat-Salé-Kénitra", 34.02, -6.84, "erp_parquet", 0.14, 0.05),
    ("MRK", "Marrakech", "Marrakech-Safi", 31.63, -8.01, "excel", 0.10, 0.04),
    ("AGA", "Agadir", "Souss-Massa", 30.42, -9.60, "excel", 0.07, 0.07),
    ("ERR", "Errachidia", "Drâa-Tafilalet", 31.93, -4.42, "excel", 0.04, 0.03),
    ("FES", "Fès", "Fès-Meknès", 34.03, -5.00, "pos_json", 0.10, 0.04),
    ("OUJ", "Oujda", "Oriental", 34.68, -1.91, "pos_json", 0.06, -0.06),
    ("TNG", "Tanger", "Tanger-Tétouan-Al Hoceïma", 35.76, -5.83, "csv_fr", 0.10, 0.16),
    ("BML", "Béni Mellal", "Béni Mellal-Khénifra", 32.34, -6.36, "csv_fr", 0.07, 0.02),
    ("LAA", "Laâyoune", "Laâyoune-Sakia El Hamra", 27.15, -13.20, "csv_fr", 0.05, 0.10),
]

PLANTS = {
    "PLT-MOH": ("Usine Mohammedia", ["CAS", "RBA", "MRK", "AGA", "BML", "LAA"]),
    "PLT-MEK": ("Usine Meknès", ["FES", "OUJ", "TNG", "ERR"]),
}

# sku, name, category, price MAD, unit cost MAD, shelf life days, base qty/line,
# ramadan multiplier, heat sensitivity (+% per °C above 22)
PRODUCTS = [
    ("LT-PAS-1L", "Lait pasteurisé 1L", "Lait", 7.00, 5.40, 6, 14, 1.45, 0.000),
    ("LT-PAS-05", "Lait pasteurisé 0.5L", "Lait", 3.80, 2.90, 6, 10, 1.40, 0.000),
    ("LT-UHT-1L", "Lait UHT 1L", "Lait", 8.50, 6.30, 120, 9, 1.25, 0.000),
    ("LBN-1L", "Lben 1L", "Lben & Raïb", 8.00, 5.60, 10, 8, 1.85, 0.012),
    ("LBN-05", "Lben 0.5L", "Lben & Raïb", 4.50, 3.10, 10, 9, 1.80, 0.012),
    ("RAIB-110", "Raïb nature 110g", "Lben & Raïb", 2.00, 1.30, 21, 24, 1.70, 0.004),
    ("YAO-NAT-4", "Yaourt nature x4", "Yaourts", 9.00, 6.10, 28, 6, 1.20, 0.003),
    ("YAO-FRT-4", "Yaourt aux fruits x4", "Yaourts", 10.50, 7.00, 28, 6, 1.15, 0.003),
    ("YAB-FRS-1L", "Yaourt à boire fraise 1L", "Yaourts", 12.00, 8.20, 21, 4, 1.30, 0.015),
    ("JBN-500", "Jben frais 500g", "Fromages", 18.00, 12.50, 12, 3, 1.60, -0.004),
    ("FRM-FND-8", "Fromage fondu 8 portions", "Fromages", 14.00, 9.60, 180, 4, 1.25, -0.006),
    ("BEU-250", "Beurre 250g", "Beurre & Crème", 24.00, 17.50, 90, 2, 1.35, -0.010),
    ("CRM-200", "Crème fraîche 200ml", "Beurre & Crème", 9.00, 6.20, 21, 3, 1.50, -0.005),
]

# type, share, size multiplier, daily order prob, discount
CUSTOMER_TYPES = [
    ("Épicerie (hanout)", 0.52, 1.0, 0.30, 0.00),
    ("Supermarché", 0.14, 4.0, 0.38, 0.04),
    ("Hypermarché", 0.03, 14.0, 0.55, 0.08),
    ("Café / Hôtel / Restaurant", 0.13, 1.6, 0.22, 0.02),
    ("Grossiste", 0.11, 9.0, 0.20, 0.10),
    ("Boulangerie-Pâtisserie", 0.07, 1.4, 0.26, 0.02),
]

N_CUSTOMERS = 1200

# Ramadan (approx.) and Eid al-Adha dates
RAMADAN = [(dt.date(2025, 3, 1), dt.date(2025, 3, 30)), (dt.date(2026, 2, 18), dt.date(2026, 3, 19))]
EID_ADHA = [dt.date(2025, 6, 7), dt.date(2026, 5, 27)]
PRICE_INCREASE_DATE = dt.date(2026, 3, 1)   # +4% list prices
PRICE_INCREASE = 0.04
