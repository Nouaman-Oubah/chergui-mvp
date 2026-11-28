"""Generate SYNTHETIC source data for Chergui, as each region's system would export it.

Every region runs a different system, so the raw files really are messy:
  - Casablanca / Rabat      -> modern ERP, monthly Parquet exports (English columns)
  - Marrakech / Agadir / Errachidia -> Excel workbooks typed by staff (French columns,
                               dd/mm/yyyy dates, product *names* with spelling variants)
  - Fès / Oujda             -> sales-force POS app, nested JSON lines, epoch timestamps
  - Tanger / Béni Mellal / Laâyoune -> legacy CSV (semicolon, decimal comma, old article codes,
                               a few duplicated and incomplete rows)
Plus: warehouse stock (CSV), plant production (JSON), CRM customers and feedback,
finance receivables (CSV) and external weather.

Business stories hidden in the data (for demos):
  1. Ramadan: lben, raïb, jben and milk jump; cafés/restaurants drop.
  2. Tanger grows fast (+16%/yr); Oujda declines (-6%/yr).
  3. Marrakech: competitor promotion from 15 Aug 2026, lben and yogurts down ~22%.
  4. Agadir: delivery disruption Sep–Oct 2026 -> stockouts and complaints.
  5. Laâyoune and Errachidia depots overstock fresh products -> expiry waste.
  6. ~10% of customers churned; ~25 are declining right now.
  7. +4% price increase on 1 March 2026. Hot days lift drinkable products.
"""
from __future__ import annotations

import json
import shutil
import unicodedata
import datetime as dt

import numpy as np
import pandas as pd

from .config import (RAW, START, END, SEED, DEPOTS, PLANTS, PRODUCTS, CUSTOMER_TYPES,
                     N_CUSTOMERS, RAMADAN, EID_ADHA, PRICE_INCREASE_DATE, PRICE_INCREASE)

rng = np.random.default_rng(SEED)

NAME_WORDS = ["Al Amal", "Nour", "Atlas", "Al Baraka", "Salam", "Yasmine", "Al Fath", "Assafa",
              "Riad", "Zitouna", "Al Khair", "Bab Doukkala", "Andalous", "Hassania", "Al Majd",
              "Ifrane", "Oasis", "Al Wafa", "Chams", "Al Firdaws", "Tifawin", "Argana", "Menara",
              "Al Massira", "Anfa", "Bouregreg", "Saiss", "Agdal", "Al Qods", "Ennakhil", "Tilila",
              "Al Mounia", "Rif", "Sahara", "Dakhla", "Al Hamra", "Toubkal", "Oum Rabia", "Moulouya"]
TYPE_PREFIX = {"Épicerie (hanout)": "Épicerie", "Supermarché": "Supermarché",
               "Hypermarché": "Hyper", "Café / Hôtel / Restaurant": "Café",
               "Grossiste": "Dépôt Grossiste", "Boulangerie-Pâtisserie": "Boulangerie"}
DEPOT_SUFFIX = {"CAS": ["Maârif", "Sidi Maarouf", "Hay Hassani", "Ain Sebaa", "Derb Sultan", "Bernoussi"],
                "RBA": ["Agdal", "Hay Riad", "Salé", "Témara", "Kénitra"],
                "MRK": ["Guéliz", "Daoudiate", "Massira", "Safi", "Médina"],
                "AGA": ["Talborjt", "Inezgane", "Ait Melloul", "Dcheira"],
                "ERR": ["Centre", "Ouarzazate", "Rissani", "Zagora"],
                "FES": ["Saiss", "Fès Jdid", "Meknès", "Narjiss"],
                "OUJ": ["Centre", "Nador", "Berkane", "Lazaret"],
                "TNG": ["Malabata", "Béni Makada", "Tétouan", "Larache", "Martil"],
                "BML": ["Centre", "Khénifra", "Fquih Ben Salah", "Azilal"],
                "LAA": ["Centre", "Dakhla", "Boujdour", "Tarfaya"]}

FEEDBACK = {
    "late_delivery": [
        "Livraison arrivée avec 2 jours de retard, les clients demandent le lben.",
        "Le camion n'est pas passé ce matin, on a manqué de lait toute la journée.",
        "L'kamion t3ttel bzaf had simana, l7lib ma wselch.",
        "Rupture de stock sur le lait pasteurisé depuis 3 jours, merci de réagir.",
        "تأخر التوصيل مرة أخرى هذا الأسبوع، الزبناء يطلبون الحليب",
        "Commande livrée incomplète, il manquait les raïbs et le jben.",
    ],
    "quality": [
        "Plusieurs yaourts gonflés dans le dernier lot, à reprendre.",
        "Le lben avait un goût acide, deux clients l'ont ramené.",
        "Chi bouteilles dyal lben kanu m7loulin, khasskom tchoufo l'emballage.",
        "Date de péremption trop courte à la livraison pour le jben.",
        "الياغورت وصل دافئ، سلسلة التبريد ما كانتش مزيانة",
    ],
    "price": [
        "Le concurrent fait -20% sur le lben, nos clients changent de marque.",
        "Prix trop élevé depuis l'augmentation, les marges sont faibles.",
        "L'concurrent 3tana promo kbira, ila ma nqesstouch taman ghadi nbdel.",
        "Une marque concurrente propose 2+1 sur les yaourts dans le quartier.",
        "الثمن غالي بزاف مقارنة مع المنافس",
    ],
    "service": [
        "Le commercial ne passe plus depuis un mois.",
        "Impossible de joindre le service client pour un avoir.",
        "Facture erronée, la remise n'a pas été appliquée.",
        "Lcommercial ma bqach kayji, khasna chi wa7ed ytsel bina.",
    ],
    "positive": [
        "Très bonne qualité du lben, les clients adorent.",
        "Livraison toujours à l'heure, merci à l'équipe.",
        "Les nouveaux yaourts aux fruits se vendent très bien.",
        "Lben dyalkom howa li kaytbaa bzaf f Ramadan, bravo.",
        "منتوج ممتاز والتوصيل في الوقت",
    ],
    "request": [
        "Pouvez-vous augmenter la quantité de raïb pour le Ramadan ?",
        "On voudrait référencer le beurre 250g, merci de nous envoyer le commercial.",
        "Bghina format 2L dyal lben ila momkin.",
        "Demande d'un frigo présentoir pour mieux exposer les produits.",
    ],
}


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _in_ranges(dates: pd.DatetimeIndex, ranges) -> np.ndarray:
    mask = np.zeros(len(dates), dtype=bool)
    for a, b in ranges:
        mask |= (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))
    return mask


def build_reference():
    prod = pd.DataFrame(PRODUCTS, columns=["sku", "name", "category", "price_mad", "cost_mad",
                                           "shelf_life_days", "base_qty", "ramadan_mult", "heat_sens"])
    prod["legacy_article_code"] = [f"ART-{1001 + i}" for i in range(len(prod))]
    prod["pos_ref"] = prod["sku"].str.lower().str.replace("-", "", regex=False)
    return prod


def build_customers():
    depots = pd.DataFrame(DEPOTS, columns=["depot", "city", "region", "lat", "lon", "system", "share", "trend"])
    types = pd.DataFrame(CUSTOMER_TYPES, columns=["type", "share", "size", "p_order", "discount"])
    depot_idx = rng.choice(len(depots), size=N_CUSTOMERS, p=depots["share"] / depots["share"].sum())
    type_idx = rng.choice(len(types), size=N_CUSTOMERS, p=types["share"] / types["share"].sum())
    rows, local_counter = [], {d: 0 for d in depots["depot"]}
    span = (END - START).days
    for i in range(N_CUSTOMERS):
        d = depots.iloc[depot_idx[i]]
        t = types.iloc[type_idx[i]]
        local_counter[d.depot] += 1
        n = local_counter[d.depot]
        legacy = {"erp_parquet": f"CUST{n:05d}", "excel": f"{d.depot}{n:04d}",
                  "pos_json": f"{d.depot.lower()}-{n}", "csv_fr": f"CL-{n:04d}"}[d.system]
        onboard = START + dt.timedelta(days=int(rng.integers(0, span * 0.55))) if rng.random() < 0.07 else START
        # churn: ~10% left during the period, ~4% are declining now (churn after END)
        r = rng.random()
        if r < 0.10:
            churn = START + dt.timedelta(days=int(rng.integers(120, span - 20)))
            churn = max(churn, onboard + dt.timedelta(days=90))
        elif r < 0.145:
            churn = END + dt.timedelta(days=int(rng.integers(15, 60)))
        else:
            churn = None
        suffix = rng.choice(DEPOT_SUFFIX[d.depot])
        size = float(t["size"] * rng.lognormal(0, 0.45))
        rows.append(dict(
            customer_id=f"CHG-{i + 1:06d}", legacy_code=legacy, source_system=d.system,
            name=f"{TYPE_PREFIX[t.type]} {rng.choice(NAME_WORDS)} {suffix}",
            type=t.type, depot=d.depot, city=d.city, region=d.region,
            lat=round(d.lat + rng.normal(0, 0.08), 5), lon=round(d.lon + rng.normal(0, 0.08), 5),
            rep_id=f"REP-{d.depot}-{int(rng.integers(1, 4))}",
            onboard_date=onboard, churn_date=churn, size=size,
            p_order=float(np.clip(t.p_order * rng.uniform(0.7, 1.3), 0.05, 0.9)),
            discount=float(t.discount),
            credit_limit_mad=float(round(size * 9000, -2)),
        ))
    return pd.DataFrame(rows), depots


def build_weather(dates, depots):
    doy = dates.dayofyear.values
    out = []
    base = {"CAS": 22, "RBA": 22, "MRK": 27, "AGA": 25, "ERR": 26, "FES": 25, "OUJ": 24,
            "TNG": 21, "BML": 26, "LAA": 25}
    amp = {"CAS": 5, "RBA": 6, "MRK": 10, "AGA": 5, "ERR": 12, "FES": 10, "OUJ": 9,
           "TNG": 6, "BML": 11, "LAA": 3}
    tmax = np.zeros((len(dates), len(depots)))
    for j, d in enumerate(depots["depot"]):
        t = base[d] + amp[d] * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 2.2, len(dates))
        # a few heatwaves (chergui wind!)
        for _ in range(4):
            s = rng.integers(150, 600)
            t[s:s + 4] += rng.uniform(5, 9)
        tmax[:, j] = t
        out.append(pd.DataFrame({"date": dates.date, "city": depots.loc[j, "city"],
                                 "tmax_c": np.round(t, 1)}))
    return pd.concat(out), tmax


def simulate_sales(dates, customers, depots, prod, tmax):
    n_d, n_c, n_s = len(dates), len(customers), len(prod)
    depot_pos = {d: j for j, d in enumerate(depots["depot"])}
    c_depot = customers["depot"].map(depot_pos).values
    years = (dates - pd.Timestamp(START)).days.values / 365.0
    ram = _in_ranges(dates, RAMADAN)
    eid = _in_ranges(dates, [(e - dt.timedelta(days=1), e + dt.timedelta(days=2)) for e in EID_ADHA])
    dow = dates.dayofweek.values
    dow_mult = np.array([1.0, 0.97, 1.0, 1.02, 0.94, 1.08, 0.82])[dow]

    # --- season x sku (n_d, n_s)
    season = np.ones((n_d, n_s))
    season[ram, :] *= prod["ramadan_mult"].values
    season[eid, :] *= 0.55
    # --- depot effects (n_d, n_dep, n_s): trend, heat, events
    dep_eff = np.ones((n_d, len(depots), n_s))
    dep_eff *= (1 + depots["trend"].values[None, :, None]) ** years[:, None, None]
    heat = np.clip(tmax - 22, -10, 20)[:, :, None] * prod["heat_sens"].values[None, None, :]
    dep_eff *= np.clip(1 + heat, 0.7, 1.4)
    mrk = depot_pos["MRK"]
    promo = dates >= pd.Timestamp("2026-08-15")
    hit = prod["sku"].isin(["LBN-1L", "LBN-05", "YAO-NAT-4", "YAO-FRT-4", "YAB-FRS-1L"]).values
    dep_eff[np.ix_(promo, [mrk], hit)] *= 0.78

    # --- customer activity (n_d, n_c)
    onboard = pd.to_datetime(customers["onboard_date"]).values
    churn = pd.to_datetime(customers["churn_date"]).values  # NaT allowed
    dvals = dates.values[:, None]
    active = dvals >= onboard[None, :]
    has_churn = ~pd.isna(churn)
    churn_filled = np.where(has_churn, churn, np.datetime64("2100-01-01"))
    active &= dvals < churn_filled[None, :]
    days_to_churn = (churn_filled[None, :] - dvals).astype("timedelta64[D]").astype(float)
    decline = np.clip(days_to_churn / 75.0, 0.25, 1.0)  # fades during the 75 days before leaving
    is_chr = (customers["type"] == "Café / Hôtel / Restaurant").values
    p = customers["p_order"].values[None, :] * dow_mult[:, None] * decline
    p = np.where(ram[:, None] & is_chr[None, :], p * 0.6, p)
    # Agadir disruption: customers order less when deliveries fail
    aga = (customers["depot"] == "AGA").values
    disr = (dates >= pd.Timestamp("2026-09-01")) & (dates <= pd.Timestamp("2026-10-31"))
    p = np.where(disr[:, None] & aga[None, :], p * 0.7, p)
    orders = (rng.random((n_d, n_c)) < p) & active
    od, oc = np.nonzero(orders)
    n_o = len(od)

    # assortment: which SKUs each customer buys
    assort = rng.random((n_c, n_s)) < rng.uniform(0.35, 0.9, (n_c, 1))
    pick = (rng.random((n_o, n_s)) < 0.62) & assort[oc]
    li_o, li_s = np.nonzero(pick)
    d_idx, c_idx = od[li_o], oc[li_o]
    lam = (prod["base_qty"].values[li_s] * customers["size"].values[c_idx]
           * season[d_idx, li_s] * dep_eff[d_idx, c_depot[c_idx], li_s] * decline[d_idx, c_idx])
    lam = np.where(ram[d_idx] & is_chr[c_idx], lam * 0.7, lam)
    qty = rng.poisson(lam)
    keep = qty > 0
    d_idx, c_idx, li_s, qty, li_o = d_idx[keep], c_idx[keep], li_s[keep], qty[keep], li_o[keep]
    price = prod["price_mad"].values[li_s] * np.where(
        dates.values[d_idx] >= np.datetime64(PRICE_INCREASE_DATE), 1 + PRICE_INCREASE, 1.0)
    disc = customers["discount"].values[c_idx]
    lines = pd.DataFrame({
        "date": dates.values[d_idx], "depot": customers["depot"].values[c_idx],
        "customer_id": customers["customer_id"].values[c_idx],
        "legacy_code": customers["legacy_code"].values[c_idx],
        "sku": prod["sku"].values[li_s], "qty": qty, "unit_price": np.round(price, 2),
        "discount_pct": np.round(disc * 100, 1), "order_no": li_o,
    })
    lines["amount"] = np.round(lines["qty"] * lines["unit_price"] * (1 - lines["discount_pct"] / 100), 2)
    return lines


def simulate_inventory(lines, dates, depots, prod):
    demand = (lines.groupby(["date", "depot", "sku"])["qty"].sum()
              .unstack(["depot", "sku"]).reindex(dates).fillna(0))
    cols = pd.MultiIndex.from_product([depots["depot"], prod["sku"]])
    demand = demand.reindex(columns=cols).fillna(0)
    D = demand.values
    n_d, n_k = D.shape
    shelf = np.tile(prod["shelf_life_days"].values, len(depots))
    # stock policy (days of cover) per depot — some depots are badly tuned
    cover_by_depot = {"CAS": 2.2, "RBA": 2.4, "MRK": 2.6, "AGA": 1.6, "ERR": 3.6, "FES": 2.3,
                      "OUJ": 2.8, "TNG": 1.7, "BML": 2.5, "LAA": 3.8}
    cover = np.repeat([cover_by_depot[d] for d in depots["depot"]], len(prod)).astype(float)
    cover = np.minimum(cover, shelf * 0.7)
    cover = np.where(shelf > 60, cover * 3.0, cover)   # long-life products held longer
    aga_cols = np.repeat(depots["depot"].values == "AGA", len(prod))
    stock = D[:14].mean(0) * cover
    rec = np.zeros_like(D); opening = np.zeros_like(D); sold = np.zeros_like(D)
    exp = np.zeros_like(D); close = np.zeros_like(D)
    avg = D[:14].mean(0)
    for t in range(n_d):
        opening[t] = stock
        r = np.maximum(0, avg * cover * rng.uniform(0.85, 1.25, n_k) + avg - stock)
        if pd.Timestamp("2026-09-01") <= dates[t] <= pd.Timestamp("2026-10-31"):
            r = np.where(aga_cols, r * rng.uniform(0.35, 0.75, n_k), r)
        r = np.round(r)
        stock = stock + r
        s = np.minimum(stock, D[t])
        stock = stock - s
        fresh = shelf <= 30
        e = np.where(fresh, np.maximum(0, stock - avg * shelf * 0.35) * 0.35 + stock * 0.012, stock * 0.001)
        e = np.round(np.minimum(e, stock))
        stock = stock - e
        rec[t], sold[t], exp[t], close[t] = r, s, e, stock
        avg = 0.85 * avg + 0.15 * D[t]
    recs = []
    for k, (dep, sku) in enumerate(cols):
        recs.append(pd.DataFrame({"date": dates.date, "depot": dep, "sku": sku,
                                  "opening": opening[:, k], "received": rec[:, k],
                                  "shipped": sold[:, k], "expired": exp[:, k], "closing": close[:, k]}))
    inv = pd.concat(recs, ignore_index=True)
    for c in ["opening", "received", "shipped", "expired", "closing"]:
        inv[c] = inv[c].round().astype(int)
    return inv


def _excel_name(name: str) -> str:
    """Staff type product names by hand: case, accents and spacing vary."""
    r = rng.random()
    if r < 0.45:
        return name
    if r < 0.65:
        return name.upper()
    if r < 0.80:
        return _strip_accents(name).lower()
    if r < 0.92:
        return name.replace("1L", "1 L").replace("0.5L", "0,5L").replace("x4", "X4")
    return "  " + name + " "


def write_sales_sources(lines, customers, depots, prod):
    sysmap = dict(zip(depots["depot"], depots["system"]))
    name_by_sku = dict(zip(prod["sku"], prod["name"]))
    art_by_sku = dict(zip(prod["sku"], prod["legacy_article_code"]))
    ref_by_sku = dict(zip(prod["sku"], prod["pos_ref"]))
    lines = lines.copy()
    lines["month"] = pd.to_datetime(lines["date"]).dt.strftime("%Y-%m")
    for dep, g in lines.groupby("depot"):
        system = sysmap[dep]
        g = g.sort_values(["date", "order_no"])
        g["order_id"] = dep + "-" + pd.to_datetime(g["date"]).dt.strftime("%y%m%d") + "-" + (
            g["order_no"].astype(str).str.zfill(6))
        for month, m in g.groupby("month"):
            if system == "erp_parquet":
                out = RAW / "erp_sap" / dep / f"sales_{month}.parquet"
                out.parent.mkdir(parents=True, exist_ok=True)
                df = pd.DataFrame({"order_id": m["order_id"], "order_date": pd.to_datetime(m["date"]).dt.date,
                                   "customer_code": m["legacy_code"], "sku": m["sku"],
                                   "qty": m["qty"].astype(int), "unit_price": m["unit_price"],
                                   "discount_pct": m["discount_pct"], "line_amount": m["amount"]})
                # returns are booked as negative lines in the ERP
                ret = df.sample(frac=0.003, random_state=int(rng.integers(1e9))).copy()
                ret["qty"] = -np.maximum(1, ret["qty"] // 3)
                ret["line_amount"] = np.round(ret["qty"] * ret["unit_price"], 2)
                ret["order_id"] = ret["order_id"] + "-R"
                df = pd.concat([df, ret], ignore_index=True)
                df.to_parquet(out, index=False)
            elif system == "excel":
                out = RAW / "excel_regions" / dep / f"Ventes_{dep}_{month}.xlsx"
                out.parent.mkdir(parents=True, exist_ok=True)
                df = pd.DataFrame({
                    "N° Commande": m["order_id"].values,
                    "Date": pd.to_datetime(m["date"]).dt.strftime("%d/%m/%Y").values,
                    "Code Client": m["legacy_code"].values,
                    "Désignation": [_excel_name(name_by_sku[s]) for s in m["sku"]],
                    "Quantité": m["qty"].astype(int).values,
                    "Prix Unitaire": m["unit_price"].values,
                    "Remise %": m["discount_pct"].values,
                    "Total TTC": m["amount"].values,
                })
                df.to_excel(out, index=False, sheet_name="Ventes")
            elif system == "pos_json":
                out = RAW / "pos_app" / dep / f"tickets_{month}.jsonl"
                out.parent.mkdir(parents=True, exist_ok=True)
                with open(out, "w", encoding="utf-8") as f:
                    for oid, o in m.groupby("order_id", sort=False):
                        ts = int(pd.Timestamp(o["date"].iloc[0]).timestamp()) + int(rng.integers(6, 18)) * 3600
                        rec = {"ticket": oid, "ts": ts,
                               "client": {"id": o["legacy_code"].iloc[0]},
                               "items": [{"ref": ref_by_sku[s], "q": int(q), "p": float(p), "r": float(dp)}
                                         for s, q, p, dp in zip(o["sku"], o["qty"], o["unit_price"], o["discount_pct"])],
                               "total": float(round(o["amount"].sum(), 2)), "app_version": "3.2.1"}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:  # csv_fr
                out = RAW / "legacy_csv" / dep / f"export_ventes_{month.replace('-', '')}.csv"
                out.parent.mkdir(parents=True, exist_ok=True)
                df = pd.DataFrame({"num_bl": m["order_id"].values,
                                   "date_cmd": pd.to_datetime(m["date"]).dt.strftime("%d-%m-%Y").values,
                                   "client": m["legacy_code"].values,
                                   "article": [art_by_sku[s] for s in m["sku"]],
                                   "qte": m["qty"].astype(int).values, "pu": m["unit_price"].values,
                                   "remise": m["discount_pct"].values, "montant": m["amount"].values})
                dup = df.sample(frac=0.008, random_state=int(rng.integers(1e9)))
                df = pd.concat([df, dup]).sort_values("num_bl")
                miss = rng.random(len(df)) < 0.002
                df.loc[miss, "client"] = ""
                df.to_csv(out, sep=";", decimal=",", index=False, encoding="utf-8-sig")


def write_other_sources(customers, depots, prod, inv, weather, lines):
    # CRM master data
    (RAW / "crm").mkdir(parents=True, exist_ok=True)
    cust_out = customers[["customer_id", "legacy_code", "source_system", "name", "type", "depot", "city",
                          "region", "lat", "lon", "rep_id", "onboard_date", "credit_limit_mad"]]
    cust_out.to_csv(RAW / "crm" / "customers_master.csv", index=False, encoding="utf-8")
    reps = sorted(customers["rep_id"].unique())
    first = ["Youssef", "Fatima Zahra", "Hamza", "Khadija", "Omar", "Salma", "Mehdi", "Imane", "Rachid", "Sanaa",
             "Anas", "Meryem", "Karim", "Hajar", "Ayoub", "Nadia"]
    last = ["Benali", "El Idrissi", "Alaoui", "Bennani", "Tazi", "Chraibi", "El Fassi", "Berrada", "Ouazzani",
            "Amrani", "Lahlou", "Bouzidi"]
    pd.DataFrame({"rep_id": reps,
                  "rep_name": [f"{rng.choice(first)} {rng.choice(last)}" for _ in reps],
                  "depot": [r.split("-")[1] for r in reps]}).to_csv(RAW / "crm" / "sales_reps.csv", index=False)

    # Product reference / MDM
    (RAW / "reference").mkdir(parents=True, exist_ok=True)
    prod[["sku", "name", "category", "price_mad", "cost_mad", "shelf_life_days",
          "legacy_article_code", "pos_ref"]].to_csv(RAW / "reference" / "product_catalog.csv", index=False)
    depots[["depot", "city", "region", "lat", "lon", "system"]].to_csv(RAW / "reference" / "depots.csv", index=False)

    # Warehouse stock — one CSV per depot per month
    inv = inv.copy()
    inv["month"] = pd.to_datetime(inv["date"]).dt.strftime("%Y-%m")
    for (dep, month), g in inv.groupby(["depot", "month"]):
        out = RAW / "wms_stock" / dep / f"stock_{dep}_{month}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        g.drop(columns="month").to_csv(out, index=False)

    # Plant production (JSON per plant)
    (RAW / "plants").mkdir(parents=True, exist_ok=True)
    for code, (name, served) in PLANTS.items():
        sub = inv[inv["depot"].isin(served)].groupby(["date", "sku"])["received"].sum().reset_index()
        sub["produced"] = np.round(sub["received"] * rng.uniform(1.0, 1.06, len(sub))).astype(int)
        recs = []
        for d, g in sub.groupby("date"):
            downtime = int(rng.choice([0, 0, 0, 0, 15, 30, 45, 120, 240]))
            recs.append({"date": str(d), "plant": code, "plant_name": name,
                         "line_downtime_min": downtime,
                         "output": [{"sku": s, "units": int(u)} for s, u in zip(g["sku"], g["produced"])]})
        with open(RAW / "plants" / f"production_{code}.json", "w", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False)

    # Weather (external)
    (RAW / "external").mkdir(parents=True, exist_ok=True)
    weather.to_csv(RAW / "external" / "weather_daily.csv", index=False)

    # Customer feedback (CRM / WhatsApp / rep visits)
    fb, dates = [], pd.date_range(START, END)
    cust = customers.set_index("customer_id")
    active_ids = customers["customer_id"].values
    for i in range(2200):
        d = dates[int(rng.integers(0, len(dates)))]
        cid = rng.choice(active_ids)
        dep = cust.loc[cid, "depot"]
        weights = {"late_delivery": 0.18, "quality": 0.12, "price": 0.14, "service": 0.10,
                   "positive": 0.30, "request": 0.16}
        if dep == "AGA" and pd.Timestamp("2026-09-01") <= d <= pd.Timestamp("2026-11-10"):
            weights["late_delivery"] = 1.4
        if dep == "MRK" and d >= pd.Timestamp("2026-08-15"):
            weights["price"] = 1.2
        if cust.loc[cid, "churn_date"] is not None and not pd.isna(cust.loc[cid, "churn_date"]):
            weights["service"] += 0.3; weights["price"] += 0.3
        k = list(weights); w = np.array(list(weights.values())); w /= w.sum()
        topic = rng.choice(k, p=w)
        fb.append({"feedback_id": f"FB-{i + 1:05d}", "date": d.strftime("%Y-%m-%d"),
                   "customer_id": cid, "channel": rng.choice(["WhatsApp", "Téléphone", "Visite commercial", "Email"],
                                                             p=[0.45, 0.25, 0.22, 0.08]),
                   "text": rng.choice(FEEDBACK[topic])})
    # extra Agadir/Marrakech burst so the story is visible
    for i, (dep, topic, a, b) in enumerate([("AGA", "late_delivery", "2026-09-05", "2026-11-05"),
                                            ("MRK", "price", "2026-08-20", "2026-11-25")]):
        ids = customers.loc[customers["depot"] == dep, "customer_id"].values
        span = pd.date_range(a, b)
        for j in range(90):
            fb.append({"feedback_id": f"FB-{9000 + i * 100 + j:05d}",
                       "date": span[int(rng.integers(0, len(span)))].strftime("%Y-%m-%d"),
                       "customer_id": rng.choice(ids), "channel": "WhatsApp", "text": rng.choice(FEEDBACK[topic])})
    with open(RAW / "crm" / "customer_feedback.jsonl", "w", encoding="utf-8") as f:
        for r in sorted(fb, key=lambda r: r["date"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Finance: receivables snapshot at each month end
    lines = lines.copy()
    lines["month"] = pd.to_datetime(lines["date"]).dt.to_period("M")
    monthly = lines.groupby(["customer_id", "month"])["amount"].sum().reset_index()
    late_payers = set(rng.choice(customers["customer_id"], size=45, replace=False))
    rows = []
    for _, r in monthly.iterrows():
        late = r.customer_id in late_payers
        outstanding = r.amount * (rng.uniform(0.9, 1.8) if late else rng.uniform(0.2, 0.7))
        overdue = int(rng.integers(45, 120) if late else rng.choice([0, 0, 0, 5, 12, 20, 35]))
        rows.append({"snapshot_date": (r.month.to_timestamp(how="end")).strftime("%Y-%m-%d"),
                     "customer_id": r.customer_id, "outstanding_mad": round(outstanding, 2),
                     "days_overdue": overdue})
    (RAW / "finance").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RAW / "finance" / "receivables_monthly.csv", index=False)


def main():
    if RAW.exists():
        shutil.rmtree(RAW)
    RAW.mkdir(parents=True)
    dates = pd.date_range(START, END, freq="D")
    prod = build_reference()
    customers, depots = build_customers()
    weather, tmax = build_weather(dates, depots)
    print("  simulating sales ...")
    lines = simulate_sales(dates, customers, depots, prod, tmax)
    print(f"  {len(lines):,} sales lines, {lines['amount'].sum() / 1e6:,.1f} M MAD")
    print("  simulating warehouse stock ...")
    inv = simulate_inventory(lines, dates, depots, prod)
    print("  writing source files (parquet, excel, json, csv) ...")
    write_sales_sources(lines, customers, depots, prod)
    write_other_sources(customers, depots, prod, inv, weather, lines)
    n = sum(1 for p in RAW.rglob("*") if p.is_file())
    print(f"  wrote {n} raw files to {RAW}")


if __name__ == "__main__":
    main()
