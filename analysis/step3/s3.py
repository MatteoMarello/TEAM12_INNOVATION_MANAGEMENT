"""Team 12 · Step 3 · Present value of firms (utility-scale electricity storage, client Enel).

Follows Prof. Ascione's tutorial 4 (`tutorial_4/40_present_value_score.ipynb`) and the textbook (ch. 8, "What is a
patent worth?"): four Clarivate dimensions, each normalised, then combined. Adapted to our data:
  * unit: DOCDB family; firms = Step 2 v2 entities (corporate groups);
  * window: priority years 2020-2023 (team decision). Citations and grants are still arriving for these
    families, so every indicator that depends on time is compared **within its cohort** (textbook: "compare
    applications of the same year, since recent ones are pending"; "divide by the average of patents of the
    same field and year"), and a mature-window check (2016-2019) is reported;
  * success is measured on all national applications (not EP only): 80% of the window's families are Chinese;
  * influence excludes self-citations at group level (citing and cited family share an applicant entity);
  * uncertainty: Monte Carlo weights (Dirichlet) and a bootstrap over each firm's families give rank intervals.
"""
import re
import sys
import numpy as np
import pandas as pd

INDICATORS = ["volume", "influence", "success", "globalization"]


def family_table(apps, step0):
    """One row per family: priority year, first publication, main CPC subclass, offices, PCT, quadrilateral."""
    a = apps[apps.ipr_type.str.strip() == "PI"].copy()
    for c in ["earliest_filing_year", "earliest_publn_year", "appln_filing_year"]:
        a.loc[a[c] >= 9999, c] = np.nan
    a["appln_auth"] = a.appln_auth.str.strip(); a["appln_kind"] = a.appln_kind.str.strip()
    fam = a.groupby("docdb_family_id").agg(priority_year=("earliest_filing_year", "min"),
                                           first_publn_year=("earliest_publn_year", "min")).reset_index()
    # main CPC subclass: most frequent subclass among the family's symbols (Step 0 export), ties alphabetical
    c = step0[["docdb_family_id", "cpc_codes"]].assign(sym=step0.cpc_codes.fillna("").str.split("|")).explode("sym")
    c["sub"] = c.sym.str.replace(" ", "").str[:4]
    c = c[c["sub"].str.len() == 4]
    main = (c.groupby(["docdb_family_id", "sub"]).size().rename("n").reset_index()
            .sort_values(["docdb_family_id", "n", "sub"], ascending=[True, False, True]).drop_duplicates("docdb_family_id")
            .set_index("docdb_family_id")["sub"])
    fam["cpc4"] = fam.docdb_family_id.map(main).fillna("NONE")
    nat = a[(a.appln_auth != "WO") & (a.appln_kind != "T")].copy()   # national/regional applications (no PCT request, no EP translations)
    fam["offices"] = fam.docdb_family_id.map(nat.groupby("docdb_family_id").appln_auth.nunique()).fillna(1)
    fam["quadrilateral"] = fam.docdb_family_id.map(
        nat.groupby("docdb_family_id").appln_auth.agg(lambda s: {"CN", "EP", "JP", "US"}.issubset(set(s))))
    fam["quadrilateral"] = fam.quadrilateral.fillna(False).astype(int)
    fam["pct"] = fam.docdb_family_id.isin(a.loc[a.appln_auth == "WO", "docdb_family_id"]).astype(int)
    return fam, nat


def relative_success(fam, nat):
    """Share of the family's national applications granted, each application compared with the grant rate of
    applications of the same office and filing year (1 = granted as often as an average application of its cohort)."""
    n = nat.copy()
    n["g"] = (n.granted.str.strip() == "Y").astype(float)
    n["cohort_rate"] = n.groupby(["appln_auth", "appln_filing_year"]).g.transform("mean")
    n = n[n.cohort_rate > 0]
    per_fam_raw = n.groupby("docdb_family_id").g.mean()
    per_fam_rel = n.groupby("docdb_family_id").g.sum() / n.groupby("docdb_family_id").cohort_rate.sum()
    ep = n[n.appln_auth == "EP"].groupby("docdb_family_id").g.agg(["sum", "size"])
    out = fam[["docdb_family_id"]].copy()
    out["success_raw"] = out.docdb_family_id.map(per_fam_raw)
    out["success_rel"] = out.docdb_family_id.map(per_fam_rel)
    out["ep_granted"] = out.docdb_family_id.map(ep["sum"]).fillna(0)
    out["ep_apps"] = out.docdb_family_id.map(ep["size"]).fillna(0)
    return out


def citing_entities(cap, name_map):
    """Applicant entities of citing families, with the Step 2 rules: the exact Step 2 mapping first (psn_name -> entity),
    otherwise layer 3 groups and the layer 2 brand key."""
    import entity as E
    from s2v2 import compile_groups
    groups = compile_groups()
    p = cap.drop_duplicates("person_id").copy()
    p["entity"] = p.psn_name.map(name_map)
    todo = p.entity.isna()
    clean = p.loc[todo, "psn_name"].map(E.clean_name)
    kind = [E.infer_type(s, c) for s, c in zip(p.loc[todo, "psn_sector"], clean)]
    person = p.loc[todo, "psn_sector"].fillna("").str.upper().eq("INDIVIDUAL").tolist()
    out = []
    for c, k, pers in zip(clean, kind, person):
        hit = None if pers else next((g for g, rx, *_ in groups if rx.search(c)), None)
        key = E.brand_key(c, k == "firm")
        out.append(hit or (key if key else "PSN:" + str(c)))
    p.loc[todo, "entity"] = out
    return cap.merge(p[["person_id", "entity"]], on="person_id")[["docdb_family_id", "entity"]].drop_duplicates()


def self_citations(fcit, links, citing_ent):
    """Set of (citing_family, cited_family) pairs where the two families share at least one applicant entity."""
    own = links[["docdb_family_id", "entity"]].drop_duplicates()
    cit = pd.concat([citing_ent, own]).drop_duplicates()
    m = fcit[["citing_family", "cited_family"]].drop_duplicates()
    m = m.merge(own.rename(columns={"docdb_family_id": "cited_family"}), on="cited_family")
    m = m.merge(cit.rename(columns={"docdb_family_id": "citing_family"}), on=["citing_family", "entity"])
    return set(zip(m.citing_family, m.cited_family))


def forward_citations(fam, fcit, last_year, window=None, exclude=None):
    """Distinct citing families; with `window`, only within `window` years of the cited family's first
    publication, and NaN when that window is not complete in the data (tutorial 40, section 5.1)."""
    f = fcit.merge(fam[["docdb_family_id", "first_publn_year"]], left_on="cited_family", right_on="docdb_family_id")
    f["lag"] = f.citing_publn_year - f.first_publn_year
    f = f[(f.lag >= 0) & (f.citing_publn_year <= last_year)]
    if exclude:
        f = f[[pair not in exclude for pair in zip(f.citing_family, f.cited_family)]]
    if window is not None:
        f = f[f.lag <= window]
    n = fam.docdb_family_id.map(f.groupby("cited_family").citing_family.nunique()).fillna(0)
    if window is not None:
        n = n.where(fam.first_publn_year + window <= last_year)
    return n


def normalise(fam, values, min_cohort=20):
    """Value / mean of the cohort (priority year x main CPC subclass); small cohorts fall back to the year."""
    key = fam.priority_year.astype("Int64").astype(str) + "_" + fam.cpc4
    size = values.notna().groupby(key).transform("sum")
    mean_c = values.groupby(key).transform("mean"); mean_y = values.groupby(fam.priority_year).transform("mean")
    den = mean_c.where(size >= min_cohort, mean_y)
    return (values / den).where(den > 0, 0.0).where(values.notna())


def blocking(fam, xi, top_share=0.10):
    """Families cited as X or I (novelty/inventive-step destroying) by other families: top 10% of their priority year."""
    x = xi[xi.categ.fillna("").str.contains("X|I", regex=True)]
    n = fam.docdb_family_id.map(x.groupby("cited_family").citing_family.nunique()).fillna(0)
    thr = n.groupby(fam.priority_year).transform(lambda s: s.quantile(1 - top_share))
    return n, ((n >= thr) & (n > 0)).astype(int)


def per_firm(links, fam, column, how="mean"):
    t = links.merge(fam[["docdb_family_id", column]], on="docdb_family_id")
    return t.groupby("entity")[column].agg(how)


def combine(table, weights, method, c=None):
    """Tutorial 40 section 8.5. 'mean': 100 = average scored firm. 'rrf': Reciprocal Rank Fusion, 100 = first on all."""
    w = pd.Series(weights, dtype=float); w = w / w.sum()
    t = table[w.index]
    if method == "mean":
        return 100 * (t / t.mean() * w).sum(axis=1)
    if method == "rrf":
        c = len(t) if c is None else c
        pos = t.rank(ascending=False, method="min")
        return 100 * (w * (c + 1) / (c + pos)).sum(axis=1)
    raise ValueError(method)


def rank(scores):
    return scores.rank(ascending=False, method="min").astype(int)


# ------------------------------------------------------------------------------------------- uncertainty
def rrf_positions(table):
    return table.rank(ascending=False, method="min")


def monte_carlo_weights(table, base, n=5000, concentration=None, seed=0):
    """Ranks under random weights. concentration=None: flat Dirichlet (no opinion on weights);
    a number: Dirichlet centred on `base` (higher = closer to our weights). Returns firms x n ranks."""
    rng = np.random.default_rng(seed)
    w = pd.Series(base, dtype=float); w = w / w.sum()
    alpha = np.ones(len(w)) if concentration is None else w.values * concentration
    W = rng.dirichlet(alpha, n)
    c = len(table); contrib = (c + 1) / (c + rrf_positions(table[w.index]).values)
    scores = contrib @ W.T
    ranks = (-scores).argsort(axis=0).argsort(axis=0) + 1
    return pd.DataFrame(ranks, index=table.index)


def bootstrap_ranks(links, fam, firms, n_sector, weights, cols, B=500, seed=1):
    """Resample each firm's families with replacement and recompute influence, success and globalization (volume fixed);
    returns firms x B ranks. `cols` maps indicator -> family-level column."""
    rng = np.random.default_rng(seed)
    t = links[links.entity.isin(firms)].merge(fam[["docdb_family_id"] + list(cols.values())], on="docdb_family_id")
    arrays = {f: t[t.entity == f][list(cols.values())].to_numpy(float) for f in firms}
    vol = pd.Series({f: len(arrays[f]) / n_sector for f in firms})
    out = []
    for _ in range(B):
        rows = {}
        for f, a in arrays.items():
            s = a[rng.integers(0, len(a), len(a))]
            with np.errstate(all="ignore"):
                rows[f] = np.nanmean(s, axis=0)
        tb = pd.DataFrame(rows, index=list(cols.keys())).T
        tb["volume"] = vol
        out.append(rank(combine(tb.fillna(tb.median()), weights, "rrf")))
    return pd.concat(out, axis=1)


def rta(links, seg, firms, families):
    """Revealed technological advantage: share of the firm's families in a segment / share of all families in it."""
    s = seg[seg.docdb_family_id.isin(families)]
    sector = s.groupby("segment").docdb_family_id.nunique() / len(families)
    t = links[links.entity.isin(firms) & links.docdb_family_id.isin(families)][["docdb_family_id", "entity"]].drop_duplicates()
    n = t.groupby("entity").docdb_family_id.nunique()
    fs = t.merge(s, on="docdb_family_id").groupby(["entity", "segment"]).docdb_family_id.nunique().unstack(fill_value=0)
    return fs.div(n, axis=0).div(sector, axis=1).reindex(firms)
