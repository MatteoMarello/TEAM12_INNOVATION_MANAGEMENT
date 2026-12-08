"""TEAM12 · Step 3 refinement · applicants of the CITING families (to remove self-citations at corporate-group level).
Output s23_out/citing_applicants.csv.gz : docdb_family_id (citing), person_id, psn_id, psn_name, psn_sector, person_ctry_code."""
import time, zipfile, threading, traceback
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from epo.tipdata.patstat import PatstatClient
OUT = Path("s23_out"); LOG = OUT / "log_citing.txt"
def log(*a):
    with open(LOG, "a") as f: f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")
def run():
    try:
        fc = pd.read_csv(OUT / "fcit.csv.gz")
        ids = sorted(set(fc.citing_family.astype(int)))
        db = PatstatClient(env="PROD").orm(); log("citing families", len(ids))
        def q(sql):
            res = db.execute(text(sql)); return pd.DataFrame(res.fetchall(), columns=list(res.keys()))
        B = 5000; files = []
        for i in range(0, len(ids), B):
            lst = ",".join(map(str, ids[i:i+B])); path = OUT / f"citing_{i//B:03d}.csv.gz"; files.append(path)
            if path.exists(): continue
            t = time.time()
            d = q(f"""SELECT DISTINCT a.docdb_family_id, pa.person_id, p.psn_id, p.psn_name, p.psn_sector, p.person_ctry_code
                      FROM tls201_appln a JOIN tls207_pers_appln pa ON pa.appln_id = a.appln_id JOIN tls206_person p ON p.person_id = pa.person_id
                      WHERE a.docdb_family_id IN ({lst}) AND pa.applt_seq_nr > 0""")
            d.to_csv(path, index=False, compression="gzip"); log("citing", i // B + 1, len(d), round(time.time() - t, 1), "s")
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates()
        d.to_csv(OUT / "citing_applicants.csv.gz", index=False, compression="gzip"); log("TOTAL", len(d))
        with zipfile.ZipFile("TEAM12_S23_CITING.zip", "w", zipfile.ZIP_STORED) as z:
            z.write(OUT / "citing_applicants.csv.gz", "citing_applicants.csv.gz"); z.write(LOG, "log_citing.txt")
        log("DONE")
    except Exception:
        log("ERROR", traceback.format_exc())
threading.Thread(target=run, daemon=True).start(); print("started citing")
