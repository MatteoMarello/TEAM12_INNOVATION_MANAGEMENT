"""TEAM12 · Step 3 refinement · publication-level citations received by the families (origin APP/SEA/EXA..., category X/I/Y/A).
Output s23_out/xi.csv.gz : citing_family, cited_family, citing_auth, citn_origin, categ (all letters seen). Run on TIP after tip_extract_s23.py."""
import time, zipfile, threading, traceback
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from epo.tipdata.patstat import PatstatClient
OUT = Path("s23_out"); LOG = OUT / "log_xi.txt"
def log(*a):
    with open(LOG, "a") as f: f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")
def run():
    try:
        ids = pd.read_csv("step23_family_ids.csv").docdb_family_id.astype(int).drop_duplicates().tolist()
        db = PatstatClient(env="PROD").orm()
        def q(sql):
            res = db.execute(text(sql)); return pd.DataFrame(res.fetchall(), columns=list(res.keys()))
        B = 3000; files = []
        for i in range(0, len(ids), B):
            lst = ",".join(map(str, ids[i:i+B])); path = OUT / f"xi_{i//B:03d}.csv.gz"; files.append(path)
            if path.exists(): continue
            t = time.time()
            d = q(f"""SELECT a2.docdb_family_id AS citing_family, a1.docdb_family_id AS cited_family, p2.publn_auth AS citing_auth,
                      c.citn_origin, STRING_AGG(DISTINCT TRIM(cc.citn_categ), '') AS categ
                      FROM tls201_appln a1 JOIN tls211_pat_publn p1 ON p1.appln_id = a1.appln_id
                      JOIN tls212_citation c ON c.cited_pat_publn_id = p1.pat_publn_id
                      JOIN tls211_pat_publn p2 ON p2.pat_publn_id = c.pat_publn_id
                      JOIN tls201_appln a2 ON a2.appln_id = p2.appln_id
                      LEFT JOIN tls215_citn_categ cc ON cc.pat_publn_id = c.pat_publn_id AND cc.citn_replenished = c.citn_replenished AND cc.citn_id = c.citn_id
                      WHERE a1.docdb_family_id IN ({lst}) AND a2.docdb_family_id <> a1.docdb_family_id
                      GROUP BY 1, 2, 3, 4""")
            d.to_csv(path, index=False, compression="gzip"); log("xi", i // B + 1, len(d), "rows", round(time.time() - t, 1), "s")
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        d.to_csv(OUT / "xi.csv.gz", index=False, compression="gzip"); log("TOTAL xi", len(d))
        with zipfile.ZipFile("TEAM12_S23_PROD_EXPORT_XI.zip", "w", zipfile.ZIP_STORED) as z:
            z.write(OUT / "xi.csv.gz", "xi.csv.gz"); z.write(LOG, "log_xi.txt")
        log("DONE")
    except Exception:
        log("ERROR", traceback.format_exc())
threading.Thread(target=run, daemon=True).start(); print("started xi")
