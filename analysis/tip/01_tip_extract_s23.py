"""TEAM12 · Steps 2-3 · extraction from PATSTAT PROD on EPO TIP (run on TIP only).
Input : step23_family_ids.csv (the 57,283 Step-0 primary CORE+ENABLING families)
Output: s23_out/*.csv.gz  -> zipped to TEAM12_S23_PROD_EXPORT.zip (internal use only, do not publish)
  apps.csv.gz     every application of the families (office, kind, ipr type, grant, years, earliest filing id)
  persons.csv.gz  applicants and inventors of those applications (PSN, HAN, DOCDB std name, country, sector)
  fcit.csv.gz     forward citations between DOCDB families (TLS228) with the first publication year of the citing family
  log.txt         row counts and timings
"""
import time, zipfile, threading, traceback
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from epo.tipdata.patstat import PatstatClient

OUT = Path("s23_out"); OUT.mkdir(exist_ok=True)
LOG = OUT / "log.txt"
def log(*a):
    with open(LOG, "a") as f: f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")

def run():
    try:
        ids = pd.read_csv("step23_family_ids.csv").docdb_family_id.astype(int).drop_duplicates().tolist()
        client = PatstatClient(env="PROD"); db = client.orm()
        log("PROD client ok; families", len(ids))
        def q(sql):
            res = db.execute(text(sql)); return pd.DataFrame(res.fetchall(), columns=list(res.keys()))
        B = 4000
        batches = [ids[i:i+B] for i in range(0, len(ids), B)]
        parts = {"apps": [], "persons": [], "fcit": []}
        for i, b in enumerate(batches):
            lst = ",".join(map(str, b))
            for key, sql in [
                ("apps", f"""SELECT appln_id, docdb_family_id, appln_auth, appln_kind, ipr_type, granted, appln_filing_year,
                         earliest_filing_year, earliest_publn_year, earliest_filing_id, docdb_family_size, nb_citing_docdb_fam
                         FROM tls201_appln WHERE docdb_family_id IN ({lst})"""),
                ("persons", f"""SELECT a.docdb_family_id, pa.appln_id, pa.person_id, pa.applt_seq_nr, pa.invt_seq_nr, p.psn_id, p.psn_name,
                         p.psn_sector, p.person_ctry_code, p.han_id, p.han_name, p.han_harmonized, p.doc_std_name_id, p.doc_std_name
                         FROM tls201_appln a JOIN tls207_pers_appln pa ON pa.appln_id = a.appln_id
                         JOIN tls206_person p ON p.person_id = pa.person_id
                         WHERE a.docdb_family_id IN ({lst}) AND (pa.applt_seq_nr > 0 OR pa.invt_seq_nr > 0)"""),
                ("fcit", f"""SELECT c.docdb_family_id AS citing_family, c.cited_docdb_family_id AS cited_family,
                         MIN(a.earliest_publn_year) AS citing_publn_year, MIN(a.earliest_filing_year) AS citing_filing_year
                         FROM tls228_docdb_fam_citn c JOIN tls201_appln a ON a.docdb_family_id = c.docdb_family_id
                         WHERE c.cited_docdb_family_id IN ({lst}) GROUP BY c.docdb_family_id, c.cited_docdb_family_id"""),
            ]:
                path = OUT / f"{key}_{i:03d}.csv.gz"
                if not path.exists():
                    t = time.time(); d = q(sql); d.to_csv(path, index=False, compression="gzip")
                    log(key, i + 1, "/", len(batches), len(d), "rows", round(time.time() - t, 1), "s")
                parts[key].append(path)
        for key, files in parts.items():
            d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates()
            d.to_csv(OUT / f"{key}.csv.gz", index=False, compression="gzip"); log("TOTAL", key, len(d))
        with zipfile.ZipFile("TEAM12_S23_PROD_EXPORT.zip", "w", zipfile.ZIP_STORED) as z:
            for key in parts: z.write(OUT / f"{key}.csv.gz", f"{key}.csv.gz")
            z.write(LOG, "log.txt")
        log("DONE")
    except Exception:
        log("ERROR", traceback.format_exc())

th = threading.Thread(target=run, daemon=True); th.start()
print("started")
