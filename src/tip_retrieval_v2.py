"""Team 12 — PATSTAT PROD candidate retrieval on EPO TIP (V2, executed 3 Dec 2026).

This is the exact logic that produced the 159,187-family candidate frame:
  union( original audited V2 IDs (58,858, data/TEAM12_PROD_ALL_IDS.csv),
         expanded_direct      : family has a PI application with a direct storage CPC (18 prefixes),
         expanded_broad_grid  : same application carries a broad storage CPC AND a grid-context CPC,
         expanded_title       : any of 47 sector phrases in an application title,
         expanded_abstract    : any of 47 sector phrases in an application abstract )
Expanded routes restricted to earliest_filing_year 1990-2026; the original base is not truncated.
No negative regex, language filter or similarity threshold is applied at retrieval.
Then one representative application per family (prefer: has abstract > English abstract > has title > English title > lowest appln_id)
and the union of family CPC codes are extracted in batches of 4,000 IDs with on-disk checkpoints.
Run inside TIP:  from tip_retrieval_v2 import run; run('/home/jovyan/TEAM12_V2/work')
"""
import os, json, time, hashlib, datetime
from pathlib import Path
import pandas as pd, numpy as np
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent
ID = 'docdb_family_id'


def L(prefixes, col):
    return '(' + ' OR '.join(f"REPLACE({col},' ','') LIKE '{x}%'" for x in prefixes) + ')'


def K(keywords, col):
    return '(' + ' OR '.join(f"LOWER({col}) LIKE '%{x}%'" for x in keywords) + ')'


def route_sql(spec):
    lo, hi = spec['expansion_years']
    Y = f"a.earliest_filing_year BETWEEN {lo} AND {hi} AND a.ipr_type='PI' AND a.docdb_family_id>0"
    return {
        'direct': f"SELECT DISTINCT a.docdb_family_id f FROM tls201_appln a JOIN tls224_appln_cpc c ON a.appln_id=c.appln_id WHERE {Y} AND {L(spec['direct'], 'c.cpc_class_symbol')}",
        'broad_grid': f"SELECT DISTINCT a.docdb_family_id f FROM tls201_appln a JOIN (SELECT appln_id FROM tls224_appln_cpc GROUP BY appln_id HAVING MAX(CASE WHEN {L(spec['broad'], 'cpc_class_symbol')} THEN 1 ELSE 0 END)=1 AND MAX(CASE WHEN {L(spec['grid'], 'cpc_class_symbol')} THEN 1 ELSE 0 END)=1) g ON a.appln_id=g.appln_id WHERE {Y}",
        'title': f"SELECT DISTINCT a.docdb_family_id f FROM tls201_appln a JOIN tls202_appln_title t ON a.appln_id=t.appln_id WHERE {Y} AND {K(spec['keywords'], 't.appln_title')}",
        'abstract': f"SELECT DISTINCT a.docdb_family_id f FROM tls201_appln a JOIN tls203_appln_abstr b ON a.appln_id=b.appln_id WHERE {Y} AND {K(spec['keywords'], 'b.appln_abstract')}",
    }


TXT = """WITH a AS (SELECT appln_id, docdb_family_id, appln_auth, earliest_filing_year FROM tls201_appln WHERE ipr_type='PI' AND docdb_family_id IN ({ids}))
SELECT a.docdb_family_id, a.appln_id AS representative_appln_id, a.appln_auth AS representative_auth, a.earliest_filing_year AS representative_filing_year,
 t.appln_title, t.appln_title_lg AS title_language, b.appln_abstract, b.appln_abstract_lg AS abstract_language,
 COUNT(*) OVER (PARTITION BY a.docdb_family_id) AS n_pi_applications,
 MIN(IF(a.earliest_filing_year=9999,NULL,a.earliest_filing_year)) OVER (PARTITION BY a.docdb_family_id) AS family_earliest_filing_year,
 ROW_NUMBER() OVER (PARTITION BY a.docdb_family_id ORDER BY IF(b.appln_abstract IS NOT NULL AND TRIM(b.appln_abstract)!='',0,1), IF(LOWER(b.appln_abstract_lg)='en',0,1), IF(t.appln_title IS NOT NULL AND TRIM(t.appln_title)!='',0,1), IF(LOWER(t.appln_title_lg)='en',0,1), a.appln_id) AS rn
FROM a LEFT JOIN tls202_appln_title t ON a.appln_id=t.appln_id LEFT JOIN tls203_appln_abstr b ON a.appln_id=b.appln_id
QUALIFY rn=1"""
CPCQ = """SELECT a.docdb_family_id, STRING_AGG(DISTINCT REPLACE(c.cpc_class_symbol,' ',''), '|' ORDER BY REPLACE(c.cpc_class_symbol,' ','')) AS cpc_codes
FROM tls201_appln a JOIN tls224_appln_cpc c ON a.appln_id=c.appln_id WHERE a.ipr_type='PI' AND a.docdb_family_id IN ({ids}) GROUP BY a.docdb_family_id"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def run(work, batch=4000):
    from epo.tipdata.patstat import PatstatClient
    client = PatstatClient(env='PROD'); db = client.orm()  # explicit PROD
    n_appln = db.execute(text('SELECT COUNT(*) FROM tls201_appln')).scalar()
    print('PROD tls201 rows:', n_appln)  # 146,147,007 on 3 Dec 2026 (TEST is a small subset)
    work = Path(work); (work / 'routes').mkdir(parents=True, exist_ok=True); (work / 'extract/batches').mkdir(parents=True, exist_ok=True)
    spec = json.loads((ROOT / 'data/retrieval_spec.json').read_text()); R = route_sql(spec); S = {}
    for k, q in R.items():
        p = work / 'routes' / f'{k}.csv'
        if not p.exists():
            t = time.time(); ids = sorted({int(r[0]) for r in db.execute(text(q)).fetchall()})
            pd.DataFrame({ID: ids}).to_csv(p, index=False); print(k, len(ids), round(time.time() - t, 1), 's')
        S[k] = set(pd.read_csv(p)[ID])
    base = pd.read_csv(ROOT / 'data/TEAM12_PROD_ALL_IDS.csv'); B = set(base[ID]); ch = dict(zip(base[ID], base.source_channel))
    U = sorted(set().union(*S.values()) | B)
    routes = ['|'.join(([f'original_V2_{ch[i]}'] if i in B else []) + [f'expanded_{k}' for k in S if i in S[k]]) for i in U]
    cand = pd.DataFrame({ID: U, 'retrieval_routes': routes}); cand.to_csv(work / 'extract/candidate_ids.csv', index=False)
    for s in range(0, len(U), batch):
        p = work / f'extract/batches/{s:07d}.csv'
        if p.exists(): continue
        b = U[s:s + batch]; il = ','.join(map(str, b))
        t = pd.DataFrame(db.execute(text(TXT.format(ids=il))).mappings().all())
        c = pd.DataFrame(db.execute(text(CPCQ.format(ids=il))).mappings().all())
        d = pd.DataFrame({ID: b}).merge(t.drop(columns=['rn']), how='left', on=ID).merge(c, how='left', on=ID)
        assert d[ID].is_unique and len(d) == len(b)
        d.to_csv(str(p) + '.tmp', index=False); os.replace(str(p) + '.tmp', p); print('extracted', s + len(b), '/', len(U), flush=True)
    P = pd.concat([pd.read_csv(p, keep_default_na=False, low_memory=False) for p in sorted((work / 'extract/batches').glob('*.csv'))], ignore_index=True)
    assert P[ID].tolist() == U
    P = P.merge(cand, on=ID, validate='1:1')
    P['evidence_status'] = np.where(P.representative_appln_id.astype(str).str.strip().isin(['', 'nan']), 'not_found_in_current_PROD', 'found')
    P['source_environment'] = 'PATSTAT_PROD_TIP'
    out = work / 'extract/prod_texts.csv'; P.to_csv(out, index=False)
    test = set(pd.read_csv(ROOT / 'data/test_original_texts.csv')[ID])
    ab = P.appln_abstract.astype(str).str.strip().eq(''); ti = P.appln_title.astype(str).str.strip().eq('')
    man = dict(environment='PROD', db_rows_tls201=int(n_appln), total_candidates=len(P), routes={k: len(v) for k, v in S.items()}, original_base=len(B),
               new_vs_original_base=len(set(U) - B), test_in_union=len(test & set(U)), test_missing=len(test - set(U)), missing_abstract=int(ab.sum()),
               missing_both=int((ab & ti).sum()), text_sha256=sha(out), retrieval_sql={'routes': R, 'text': TXT, 'cpc': CPCQ},
               utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (work / 'extract/prod_texts_manifest.json').write_text(json.dumps(man, indent=2))
    return man
