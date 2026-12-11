"""TEAM12 · Step 4 · the client's portfolio (tutorial 50, 2.3): all the families of Enel, in every technology.
Run on TIP, from the root of the repository clone:  nohup python analysis/tip/03_tip_extract_client.py > client.out 2>&1 &
Output: s4_out/client_names.csv (applicant names caught by the pattern: check them) and
        s4_out/client_families.csv (family, priority year, offices, CPC main groups); PATSTAT on TIP runs on BigQuery SQL, zipped to TEAM12_S4_CLIENT.zip"""
import time, zipfile, traceback
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from epo.tipdata.patstat import PatstatClient

OUT = Path("s4_out"); OUT.mkdir(exist_ok=True)
LOG = OUT / "log_client.txt"
# Enel group: Enel SpA and its companies (Enel Green Power, Enel X, Enel Distribuzione / e-distribuzione, Enel Produzione,
# Enel Ingegneria e Ricerca), Endesa (Spain, 70% Enel). Psn names are upper case.
PATTERN = r"^(ENEL|ENDESA)\b"


def log(*a):
    with open(LOG, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")


def main():
    try:
        db = PatstatClient(env="PROD").orm()

        def q(sql):
            res = db.execute(text(sql))
            return pd.DataFrame(res.fetchall(), columns=list(res.keys()))

        names = q(f"""SELECT p.psn_name, p.person_ctry_code, COUNT(DISTINCT a.docdb_family_id) AS families
                      FROM tls206_person p JOIN tls207_pers_appln pa ON pa.person_id = p.person_id AND pa.applt_seq_nr > 0
                      JOIN tls201_appln a ON a.appln_id = pa.appln_id
                      WHERE REGEXP_CONTAINS(p.psn_name, r'{PATTERN}') AND NOT REGEXP_CONTAINS(p.psn_name, r'^ENEL-PC') AND p.psn_sector LIKE '%COMPANY%'
                      GROUP BY 1, 2 ORDER BY 3 DESC""")
        names.to_csv(OUT / "client_names.csv", index=False)
        log("names", len(names))
        fams = q(f"""SELECT a.docdb_family_id, MIN(a.earliest_filing_year) AS priority_year,
                     STRING_AGG(DISTINCT a.appln_auth, '|') AS offices,
                     STRING_AGG(DISTINCT SPLIT(REPLACE(c.cpc_class_symbol, ' ', ''), '/')[SAFE_OFFSET(0)], '|') AS cpc_groups
                     FROM tls206_person p JOIN tls207_pers_appln pa ON pa.person_id = p.person_id AND pa.applt_seq_nr > 0
                     JOIN tls201_appln a ON a.appln_id = pa.appln_id
                     LEFT JOIN tls224_appln_cpc c ON c.appln_id = a.appln_id
                     WHERE REGEXP_CONTAINS(p.psn_name, r'{PATTERN}') AND NOT REGEXP_CONTAINS(p.psn_name, r'^ENEL-PC') AND p.psn_sector LIKE '%COMPANY%'
                     GROUP BY 1""")
        fams.to_csv(OUT / "client_families.csv", index=False)
        log("families", len(fams))
        with zipfile.ZipFile("TEAM12_S4_CLIENT.zip", "w") as z:
            for f in ["client_names.csv", "client_families.csv", "log_client.txt"]:
                z.write(OUT / f, f)
        log("DONE")
    except Exception:
        log("ERROR", traceback.format_exc())


if __name__ == "__main__":
    main()
