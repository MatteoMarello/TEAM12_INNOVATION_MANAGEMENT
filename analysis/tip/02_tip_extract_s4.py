"""TEAM12 · Step 4 · extraction from PATSTAT PROD on EPO TIP (run on TIP only; internal use, do not publish the output).
Input : the 57,283 Step-0 primary families (CORE+ENABLING), read from this repository:
        data/prod_classifications_no_text.csv.gz, include_in_primary == True
Run   : on TIP, in a terminal, from the root of the repository clone:
        nohup python analysis/tip/02_tip_extract_s4.py > s4.out 2>&1 &
Output: s4_out/*.csv.gz, zipped to TEAM12_S4_PROD_EXPORT.zip
  dates.csv.gz  every application of the families: office, kind, filing date, first publication date, PCT link,
                number of applicants and inventors (TLS201)  -> family at publication, team (tutorial 50, 4.1-4.2)
  bwd.csv.gz    citations made by every publication of the families (TLS211 -> TLS212), with the publication date,
                the origin (SEA, EXA, APP...) and the categories (TLS215: X, Y, A...) -> backward citations (4.3)
  cited.csv.gz  the cited patent publications: date, family, priority year, CPC and IPC subclasses
                (TLS211 -> TLS201, TLS224, TLS209) -> originality (4.4), age of the prior art
  npl.csv.gz    the cited non-patent documents: type, has a DOI, year (TLS214; no bibliographic text) -> science (4.3)
"""
import time, zipfile, traceback
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from epo.tipdata.patstat import PatstatClient

OUT = Path("s4_out"); OUT.mkdir(exist_ok=True)
LOG = OUT / "log_s4.txt"


def log(*a):
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")


def run():
    try:
        step0 = pd.read_csv("data/prod_classifications_no_text.csv.gz", usecols=["docdb_family_id", "include_in_primary"])
        ids = step0.loc[step0.include_in_primary.astype(str).eq("True"), "docdb_family_id"].astype(int).drop_duplicates().tolist()
        assert len(ids) == 57283, len(ids)
        db = PatstatClient(env="PROD").orm()
        log("PROD client ok; families", len(ids))

        def q(sql):
            res = db.execute(text(sql))
            return pd.DataFrame(res.fetchall(), columns=list(res.keys()))

        def batched(name, keys, size, make_sql):
            files = []
            for i in range(0, len(keys), size):
                path = OUT / f"{name}_{i // size:03d}.csv.gz"
                files.append(path)
                if path.exists():
                    continue
                t = time.time()
                d = q(make_sql(",".join(map(str, keys[i:i + size]))))
                d.to_csv(path, index=False, compression="gzip")
                log(name, i // size + 1, "/", -(-len(keys) // size), len(d), "rows", round(time.time() - t, 1), "s")
            d = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True).drop_duplicates()
            d.to_csv(OUT / f"{name}.csv.gz", index=False, compression="gzip")
            log("TOTAL", name, len(d))
            return d

        batched("dates", ids, 4000, lambda lst: f"""
            SELECT appln_id, docdb_family_id, appln_auth, appln_kind, ipr_type, appln_filing_date, earliest_publn_date,
                   internat_appln_id, nb_applicants, nb_inventors
            FROM tls201_appln WHERE docdb_family_id IN ({lst})""")

        bwd = batched("bwd", ids, 2000, lambda lst: f"""
            SELECT a.docdb_family_id, p.appln_id, p.pat_publn_id, p.publn_auth, p.publn_kind, p.publn_date,
                   c.citn_replenished, c.citn_id, c.citn_origin, c.cited_pat_publn_id, c.cited_appln_id,
                   c.cited_npl_publn_id, STRING_AGG(DISTINCT TRIM(cc.citn_categ), '') AS categ
            FROM tls201_appln a
            JOIN tls211_pat_publn p ON p.appln_id = a.appln_id
            JOIN tls212_citation c ON c.pat_publn_id = p.pat_publn_id
            LEFT JOIN tls215_citn_categ cc ON cc.pat_publn_id = c.pat_publn_id
                 AND cc.citn_replenished = c.citn_replenished AND cc.citn_id = c.citn_id
            WHERE a.docdb_family_id IN ({lst})
            GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12""")

        cited = sorted({int(x) for x in bwd.cited_pat_publn_id.dropna() if int(x) > 0})
        log("distinct cited publications", len(cited))
        batched("cited", cited, 5000, lambda lst: f"""
            SELECT p.pat_publn_id, p.appln_id, p.publn_auth, p.publn_date, a.docdb_family_id, a.earliest_filing_year,
                   (SELECT STRING_AGG(DISTINCT LEFT(c.cpc_class_symbol, 4), '|') FROM tls224_appln_cpc c
                     WHERE c.appln_id = p.appln_id) AS cpc4,
                   (SELECT STRING_AGG(DISTINCT LEFT(i.ipc_class_symbol, 4), '|') FROM tls209_appln_ipc i
                     WHERE i.appln_id = p.appln_id) AS ipc4
            FROM tls211_pat_publn p JOIN tls201_appln a ON a.appln_id = p.appln_id
            WHERE p.pat_publn_id IN ({lst})""")

        npl = sorted({str(x) for x in bwd.cited_npl_publn_id.dropna().astype(str) if x not in ("0", "", "nan")})
        log("distinct cited NPL documents", len(npl))
        quoted = [f"'{x}'" for x in npl]
        try:
            batched("npl", quoted, 5000, lambda lst: f"""
                SELECT npl_publn_id, npl_type, CASE WHEN COALESCE(npl_doi, '') <> '' THEN 1 ELSE 0 END AS has_doi,
                       LEFT(npl_publn_date, 4) AS npl_year
                FROM tls214_npl_publn WHERE npl_publn_id IN ({lst})""")
        except Exception:
            log("npl with doi failed, retry with type only", traceback.format_exc()[-300:])
            for f in OUT.glob("npl_*.csv.gz"):
                f.unlink()
            batched("npl", quoted, 5000, lambda lst: f"""
                SELECT npl_publn_id, npl_type FROM tls214_npl_publn WHERE npl_publn_id IN ({lst})""")

        with zipfile.ZipFile("TEAM12_S4_PROD_EXPORT.zip", "w", zipfile.ZIP_STORED) as z:
            for name in ["dates", "bwd", "cited", "npl"]:
                z.write(OUT / f"{name}.csv.gz", f"{name}.csv.gz")
            z.write(LOG, "log_s4.txt")
        log("DONE")
    except Exception:
        log("ERROR", traceback.format_exc())


if __name__ == "__main__":
    run()
