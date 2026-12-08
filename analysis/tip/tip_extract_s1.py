"""TEAM12 · Step 1 · extraction from PATSTAT PROD on TIP (run on TIP only).
  benchmark_all.csv : ALL PATSTAT patent-of-invention families per earliest priority year (1990-2025): families, with a PCT member,
                      mean number of distinct filing offices  -> "is the sector growing faster than patenting overall?"
  benchmark_y02e.csv: same for families with any Y02E (climate-change mitigation in energy) symbol: a similar field for comparison
  wipo.csv.gz       : WIPO technology fields (TLS230) of the applications of our 57,283 families
  wipo_names.csv    : the 35 WIPO fields and 5 sectors (TLS901)"""
import time, zipfile, threading, traceback
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from epo.tipdata.patstat import PatstatClient
OUT = Path("s1_out"); OUT.mkdir(exist_ok=True); LOG = OUT / "log_s1.txt"
def log(*a):
    with open(LOG, "a") as f: f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")
def run():
    try:
        db = PatstatClient(env="PROD").orm()
        def q(sql):
            res = db.execute(text(sql)); return pd.DataFrame(res.fetchall(), columns=list(res.keys()))
        BENCH = """SELECT y AS year, COUNT(*) AS families, SUM(has_wo) AS families_pct, AVG(n_auth) AS mean_offices FROM (
                   SELECT docdb_family_id, MIN(earliest_filing_year) AS y, MAX(CASE WHEN appln_auth = 'WO' THEN 1 ELSE 0 END) AS has_wo,
                   COUNT(DISTINCT CASE WHEN appln_auth <> 'WO' THEN appln_auth END) AS n_auth
                   FROM tls201_appln WHERE ipr_type = 'PI' {extra} GROUP BY docdb_family_id) f
                   WHERE y BETWEEN 1990 AND 2025 GROUP BY y ORDER BY y"""
        t = time.time(); d = q(BENCH.format(extra="")); d.to_csv(OUT / "benchmark_all.csv", index=False); log("benchmark_all", len(d), round(time.time() - t), "s")
        t = time.time()
        d = q(BENCH.format(extra="AND docdb_family_id IN (SELECT DISTINCT a.docdb_family_id FROM tls201_appln a JOIN tls224_appln_cpc c ON c.appln_id = a.appln_id WHERE c.cpc_class_symbol LIKE 'Y02E%')"))
        d.to_csv(OUT / "benchmark_y02e.csv", index=False); log("benchmark_y02e", len(d), round(time.time() - t), "s")
        d = q("SELECT techn_field_nr, techn_sector, techn_field FROM tls901_techn_field_ipc GROUP BY techn_field_nr, techn_sector, techn_field")
        d.to_csv(OUT / "wipo_names.csv", index=False); log("wipo_names", len(d))
        ids = pd.read_csv("step23_family_ids.csv").docdb_family_id.astype(int).tolist(); B = 5000; parts = []
        for i in range(0, len(ids), B):
            lst = ",".join(map(str, ids[i:i+B]))
            parts.append(q(f"""SELECT a.docdb_family_id, t.appln_id, t.techn_field_nr, t.weight FROM tls201_appln a
                               JOIN tls230_appln_techn_field t ON t.appln_id = a.appln_id WHERE a.docdb_family_id IN ({lst})"""))
            log("wipo", i // B + 1, len(parts[-1]))
        pd.concat(parts).to_csv(OUT / "wipo.csv.gz", index=False, compression="gzip")
        with zipfile.ZipFile("TEAM12_S1_PROD_EXPORT.zip", "w") as z:
            for f in ["benchmark_all.csv", "benchmark_y02e.csv", "wipo_names.csv", "wipo.csv.gz", "log_s1.txt"]: z.write(OUT / f, f)
        log("DONE")
    except Exception:
        log("ERROR", traceback.format_exc())
threading.Thread(target=run, daemon=True).start(); print("started s1")
