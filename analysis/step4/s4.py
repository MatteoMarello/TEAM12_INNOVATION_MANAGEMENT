"""Team 12 · Step 4 · Future value of firms (utility-scale electricity storage, client Enel).

Follows Prof. Ascione's lecture "Predicting future value" (23 Nov 2026) and tutorial 50
(`tutorial_5/50_predicting_future_value.ipynb`): ingredients that exist when the application is published,
a rule-based recipe and a supervised model trained on older cohorts and tested on later ones, patent -> firm
aggregation, and the quadrant. The kick-off slide adds "prove it works": freeze time, score with the data of
that moment only, and compare with what happened afterwards (`backtest_*`).

Every function takes the family table `fam` (one row per DOCDB family, index docdb_family_id) and returns
columns aligned on its index. "Year" is the priority year (t0 of the tutorial).
"""
import re
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import sparse

# ------------------------------------------------------------------------------------------------ CPC codes
def cpc_long(step0):
    """One row per (family, CPC symbol) with main group, subclass and section.
    Kept for recombination and breadth: technology codes only, i.e. no indexing codes (main group 2000 and above,
    tutorial 50, 4.5) and no Y section (the CPC's tagging scheme for cross-sectional topics such as Y02E 'reduction
    of greenhouse gas emissions', not a technology of its own: two thirds of our families carry a Y02E tag, which
    would make every combination with it look new and 'far')."""
    c = step0[["docdb_family_id", "cpc_codes"]].assign(cpc=step0.cpc_codes.fillna("").str.split("|")).explode("cpc")
    c["cpc"] = c.cpc.str.replace(" ", "").str.upper()
    m = c.cpc.str.extract(r"^([A-H]\d{2}[A-Z])(\d+)/")
    c["subclass"], c["number"] = m[0], pd.to_numeric(m[1], errors="coerce")
    c = c.dropna(subset=["subclass"])
    c = c[c.number < 2000]
    c["group"] = c.subclass + c.number.astype(int).astype(str)
    c["section"] = c.subclass.str[0]
    return c[["docdb_family_id", "group", "subclass", "section"]].drop_duplicates()


def breadth(fam, cpc):
    """Technological breadth (Lerner 1994; tutorial 50, 4.7): distinct main groups and subclasses."""
    g = cpc.groupby("docdb_family_id")
    return pd.DataFrame({"n_groups": g.group.nunique(), "n_subclasses": g.subclass.nunique()}).reindex(fam.index).fillna(0)


def recombination(fam, cpc):
    """Novelty in recombination (Fleming 2001; Verhoeven, Bakker & Veugelers 2016; tutorial 50, 4.5).
    A pair of main groups is new for a family if its first appearance in the sector is the family's priority year.
    The reference set is the whole Step-0 sector since the first filings (1900s), so the burn-in is short.
    Returns new_pair, new_pair_far (the new pair joins two CPC sections), n_new_pairs and the pair table."""
    year = fam.priority_year
    gs = cpc.drop_duplicates(["docdb_family_id", "group"]).groupby("docdb_family_id")[["group", "section"]] \
        .apply(lambda g: sorted(zip(g.group, g.section)))
    rows = [(f, a[0], b[0], a[1] != b[1]) for f, lst in gs.items() for a, b in combinations(lst, 2)]
    pairs = pd.DataFrame(rows, columns=["docdb_family_id", "a", "b", "far"])
    pairs["year"] = pairs.docdb_family_id.map(year)
    pairs = pairs.dropna(subset=["year"])
    pairs["first_year"] = pairs.groupby(["a", "b"]).year.transform("min")
    new = pairs[pairs.year == pairs.first_year]
    out = pd.DataFrame(index=fam.index)
    out["new_pair"] = out.index.isin(new.docdb_family_id).astype(int)
    out["new_pair_far"] = out.index.isin(new.loc[new.far, "docdb_family_id"]).astype(int)
    out["n_new_pairs"] = new.groupby("docdb_family_id").size().reindex(fam.index).fillna(0)
    return out, pairs


def hot_subfields(fam, cpc, recent=3, before=3, min_recent=5):
    """Early filing in hot subfields (course construct, kick-off slide): the family enters a CPC main group that is
    growing faster than the sector, measured only on the families filed BEFORE its priority year (no leakage: at the
    first publication of a family of year t, the families of years up to t-1 are published).
      growth_g(t) = families of g in [t-3, t-1] / families of g in [t-6, t-4], divided by the same ratio for the sector
      hot_growth  = the largest log growth among the family's groups with at least `min_recent` recent families
      hot_group   = 1 if one of its groups at least doubled relative to the sector (growth >= 2)
      young_group = 1 if one of its groups appeared in the sector for the first time in the 5 years before t."""
    y = fam.priority_year.dropna().astype(int)
    c = cpc.drop_duplicates(["docdb_family_id", "group"]).copy()
    c["year"] = c.docdb_family_id.map(y)
    c = c.dropna(subset=["year"]); c["year"] = c.year.astype(int)
    years = np.arange(y.min(), y.max() + 1)
    n = c.groupby(["group", "year"]).size().unstack(fill_value=0).reindex(columns=years, fill_value=0)
    tot = y.value_counts().reindex(years, fill_value=0)
    first = n.gt(0).idxmax(axis=1)                    # first year of each group in the sector

    def span(t, a, b):                                # columns of years t-b ... t-a
        return [k for k in range(t - b, t - a + 1) if k in n.columns]

    rows = []
    for t in sorted(c.year.unique()):
        r, o = span(t, 1, recent), span(t, recent + 1, recent + before)
        rec, old = n[r].sum(axis=1), n[o].sum(axis=1)
        srec, sold = tot[r].sum(), tot[o].sum()
        g = ((rec + 1) / (old + 1)) / ((srec + 1) / (sold + 1))
        g = g.where(rec >= min_recent)
        rows.append(pd.DataFrame({"year": t, "group": g.index, "growth": g.values,
                                  "young": ((first >= t - 5) & (first <= t - 1)).values}))
    gt = pd.concat(rows, ignore_index=True)
    m = c.merge(gt, on=["year", "group"], how="left")
    out = pd.DataFrame(index=fam.index)
    lg = np.log(m.growth)
    out["hot_growth"] = lg.groupby(m.docdb_family_id).max().reindex(fam.index).clip(lower=0).fillna(0)
    out["hot_group"] = (m.growth >= 2).groupby(m.docdb_family_id).any().reindex(fam.index).fillna(False).astype(int)
    out["young_group"] = m.young.fillna(False).groupby(m.docdb_family_id).any().reindex(fam.index).fillna(False).astype(int)
    return out, gt


# ------------------------------------------------------------------------------------------------ text novelty
STOP_EXTRA = {"invention", "inventions", "discloses", "disclosed", "disclose", "relates", "related", "utility", "model",
              "provided", "provides", "comprises", "comprising", "wherein", "said", "present", "according", "embodiment",
              "embodiments", "method", "device", "system", "apparatus", "unit", "module", "first", "second", "third",
              "thereof", "therein", "used", "using", "based", "connected", "arranged", "respectively", "end", "abstract"}


def text_novelty(fam, text, prior=5, k=5, chunk=1500):
    """Text-based novelty (Kelly, Papanikolaou, Seru & Taddy 2021; Arts, Hou & Gomez 2021; kick-off slide):
    1 - mean cosine similarity of the family's title+abstract to its k most similar families of the `prior` years
    before its priority year. TF-IDF with *backward* IDF (Kelly et al.): for the families of year t the weights are
    computed on the prior-art window only, so no information from the future enters. Only the backward side is used:
    Kelly et al.'s forward similarity needs later patents and would be leakage for the newest filings."""
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    from sklearn.preprocessing import normalize
    docs = text.reindex(fam.index).fillna("").str.lower().str.replace(r"[^a-z\- ]", " ", regex=True)
    vec = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | STOP_EXTRA), token_pattern=r"(?u)\b[a-z][a-z\-]{2,}\b",
                          ngram_range=(1, 2), min_df=3, max_df=0.5, dtype=np.float32)
    C = vec.fit_transform(docs)                       # vocabulary only; weights are backward, per year, below
    C.data = 1 + np.log(C.data)                       # sublinear term frequency
    C = C.tocsr()
    year = fam.priority_year.values
    out = np.full(len(fam), np.nan)
    B = (C > 0).astype(np.float32).tocsr()
    for t in np.unique(year[~np.isnan(year)]):
        cur = np.where(year == t)[0]
        past = np.where((year >= t - prior) & (year <= t - 1))[0]
        if len(past) < 50:
            continue
        df = np.asarray(B[past].sum(axis=0)).ravel()
        idf = np.log((1 + len(past)) / (1 + df)) + 1
        D = sparse.diags(idf.astype(np.float32))
        P = normalize(C[past] @ D)
        for s in range(0, len(cur), chunk):
            idx = cur[s:s + chunk]
            Q = normalize(C[idx] @ D)
            S = (Q @ P.T).toarray()
            kk = min(k, S.shape[1])
            top = -np.sort(-S, axis=1)[:, :kk]
            out[idx] = 1 - top.mean(axis=1)
    return pd.Series(out, index=fam.index, name="text_novelty")


# ------------------------------------------------------------------------------------------------ target
def forward_window(fam, fcit, H=3, last_year=2025, exclude=None):
    """Tutorial 50, 6.3: distinct citing families (not the family itself) whose first publication falls 0..H years
    after the cited family's priority year. Missing when priority year + H is beyond the data."""
    f = fcit[fcit.citing_family != fcit.cited_family].copy()
    f["lag"] = f.citing_publn_year - f.cited_family.map(fam.priority_year)
    f = f[f.lag.between(0, H) & (f.citing_publn_year <= last_year)]
    if exclude:
        f = f[[p not in exclude for p in zip(f.citing_family, f.cited_family)]]
    n = f.groupby("cited_family").citing_family.nunique().reindex(fam.index).fillna(0)
    return n.where(fam.priority_year + H <= last_year)


def top_share_target(values, cohort, top=0.20):
    """y = 1 if strictly above the (1-top) quantile of its cohort and > 0 (tutorial 50, 6.3: 'strictly above')."""
    thr = values.groupby(cohort).transform(lambda s: s.quantile(1 - top))
    return ((values > thr) & (values > 0)).astype(float).where(values.notna()), thr


# ------------------------------------------------------------------------------------------------ firm level
def aggregate(scored, links, firms, col="p_future", top_decile=None):
    """Tutorial 50, section 7: from patent predictions to firms (mean, sum, top-decile share, max, top-3 mean)."""
    s = links[["docdb_family_id", "entity"]].drop_duplicates().merge(scored[[col]], left_on="docdb_family_id",
                                                                     right_index=True)
    if top_decile is None:
        top_decile = scored[col].quantile(0.90)
    g = s.groupby("entity")[col]
    agg = pd.DataFrame({"families": g.size(), "mean": g.mean(), "sum": g.sum(),
                        "top_decile": g.apply(lambda v: (v >= top_decile).mean()), "max": g.max(),
                        "top3": g.apply(lambda v: v.nlargest(3).mean())})
    return agg.reindex(firms) if firms is not None else agg


def ratio_to_mean(table):
    """Each column divided by its mean over the firms shown (1 = average firm), as in tutorials 40 and 50."""
    return table / table.mean()


# ------------------------------------------------------------------------------------------------ at publication
def first_publication(dates):
    """First publication date of each family: the earliest publication of any of its applications (tutorial 50, 4.2)."""
    d = dates.copy()
    for c in ["appln_filing_date", "earliest_publn_date"]:
        d[c] = pd.to_datetime(d[c], errors="coerce")
        d.loc[d[c].dt.year >= 9999, c] = pd.NaT
    d["appln_auth"] = d.appln_auth.str.strip()
    d["t0_date"] = d.docdb_family_id.map(d.groupby("docdb_family_id").earliest_publn_date.min())
    return d


def family_at_publication(fam, d):
    """family_size_pub: distinct offices where the family is filed by its first publication (WO excluded: a PCT
    request is not an office); pct_pub: a PCT request by then (tutorial 50, 4.2). Later filings (national phases at
    30 months, extensions) happen after publication: using them would be leakage."""
    at = d[d.appln_filing_date <= d.t0_date]
    out = pd.DataFrame(index=fam.index)
    out["family_size_pub"] = at[at.appln_auth != "WO"].groupby("docdb_family_id").appln_auth.nunique()
    out["pct_pub"] = at.appln_auth.eq("WO").groupby(at.docdb_family_id).any().astype(int)
    return out.reindex(fam.index).fillna(0)


def team(fam, d, persons):
    """Team and applicants (tutorial 50, 4.1), on the applications filed by the first publication. The same person
    gets a different person_id in each office, so counting distinct ids over a multi-office family would inflate
    the team of international families: we take the largest team of a single application (TLS201 nb_inventors,
    nb_applicants). academic: an applicant is a university or public research body (psn_sector)."""
    at = d[d.appln_filing_date <= d.t0_date]
    g = at.groupby("docdb_family_id")
    out = pd.DataFrame(index=fam.index)
    out["n_inventors"] = g.nb_inventors.max()
    out["n_applicants"] = g.nb_applicants.max()
    ap = persons[(persons.applt_seq_nr > 0) & persons.appln_id.isin(at.appln_id)]
    acad = ap.psn_sector.fillna("").str.contains("UNIVERSITY|GOV NON-PROFIT")
    out["academic"] = out.index.isin(ap.loc[acad, "docdb_family_id"]).astype(int)
    return out.reindex(fam.index).fillna(0)


SCIENCE_TYPES = {"s", "a"}      # TLS214 npl_type: serial (journal) article and abstract; plus any NPL with a DOI


def backward(fam, d, bwd, cited, npl, lag_days=365):
    """Backward citations, closeness to science, originality, age of the prior art and X/Y share (tutorial 50,
    4.3-4.4; Han et al. 2022; lecture: 'X, Y in search report' available at t0).
    Which citations exist at publication? The tutorial (EP sample) keeps the search phase and drops examination (EXA)
    and opposition (OPP). Our families are 78% Chinese: in DOCDB their citations sit on the grant publication, years
    later, whatever the origin code. So we keep the citations of publications that appeared within `lag_days` of the
    family's first publication (search reports published with the application or shortly after), and drop EXA/OPP.
    The same rule is applied to every family, old or new, so the model sees the same information in training and
    when it scores the newest filings."""
    b = bwd.copy()
    b["publn_date"] = pd.to_datetime(b.publn_date, errors="coerce")
    b["t0_date"] = b.docdb_family_id.map(d.groupby("docdb_family_id").t0_date.first())
    b["citn_origin"] = b.citn_origin.astype(str).str.strip()
    keep = (b.publn_date <= b.t0_date + pd.Timedelta(days=lag_days)) & ~b.citn_origin.isin(["EXA", "OPP"])
    b = b[keep]
    out = pd.DataFrame(index=fam.index)
    # patents: one cited family counts once (the same prior art is cited by several members of the family)
    c = cited.drop_duplicates("pat_publn_id").set_index("pat_publn_id")
    bp = b[b.cited_pat_publn_id.fillna(0) > 0].copy()
    bp["cited_family"] = bp.cited_pat_publn_id.map(c.docdb_family_id)
    bp["cited_family"] = bp.cited_family.fillna(-bp.cited_pat_publn_id)          # unknown family: the publication
    bp = bp[bp.cited_family != bp.docdb_family_id]
    out["backward_pat"] = bp.groupby("docdb_family_id").cited_family.nunique()
    # science: distinct non-patent documents, and those that are scientific articles (journal type or DOI)
    bn = b[~b.cited_npl_publn_id.astype(str).isin(["0", "nan", ""])].copy()
    out["backward_npl"] = bn.groupby("docdb_family_id").cited_npl_publn_id.nunique()
    if npl is not None and len(npl):
        n = npl.drop_duplicates("npl_publn_id").set_index(npl.npl_publn_id.astype(str))
        typ = bn.cited_npl_publn_id.astype(str).map(n.npl_type.astype(str).str.strip().str.lower())
        doi = bn.cited_npl_publn_id.astype(str).map(n.has_doi) if "has_doi" in n else 0
        sci = typ.isin(SCIENCE_TYPES) | (pd.Series(doi, index=bn.index).fillna(0) > 0)
        out["backward_sci"] = bn[sci].groupby("docdb_family_id").cited_npl_publn_id.nunique()
    # originality: 1 - sum of squared subclass shares over the cited families (each cited family counts once,
    # split equally over its subclasses; CPC, IPC when the cited application has no CPC); defined with >= 2
    sub = c.cpc4.fillna(c.ipc4).fillna("")
    fam_sub = (pd.DataFrame({"cited_family": c.docdb_family_id, "sub": sub.str.split("|")}).explode("sub")
               .query("sub != ''").drop_duplicates())
    lk = bp[["docdb_family_id", "cited_family"]].drop_duplicates().merge(fam_sub, on="cited_family")
    lk["w"] = 1 / lk.groupby(["docdb_family_id", "cited_family"]).sub.transform("size")
    ncf = lk.groupby("docdb_family_id").cited_family.nunique()
    s = lk.groupby(["docdb_family_id", "sub"]).w.sum() / ncf.reindex(lk.groupby(["docdb_family_id", "sub"]).w.sum()
                                                                     .index.get_level_values(0)).values
    out["originality"] = (1 - (s ** 2).groupby(level=0).sum()).where(ncf >= 2)
    # age of the prior art (Han et al. 2022, 'novelty of backward citations'): share of cited patents published in
    # the 5 years before the family's priority year
    cy = pd.to_datetime(bp.cited_pat_publn_id.map(c.publn_date), errors="coerce").dt.year
    py = bp.docdb_family_id.map(fam.priority_year)
    bp["recent"] = ((py - cy).between(0, 5)).astype(float).where(cy.notna())
    out["recent_prior_art"] = bp.groupby("docdb_family_id").recent.mean()
    # X/Y share: prior art that the search examiner judged relevant to novelty (X) or inventive step (Y)
    cat = bp.categ.fillna("").astype(str)
    has = cat.str.len() > 0
    out["search_report"] = out.index.isin(bp.loc[has, "docdb_family_id"]).astype(int)
    bp["xy"] = cat.str.contains("X|Y").astype(float).where(has)
    out["xy_share"] = bp.groupby("docdb_family_id").xy.mean()
    return out.reindex(fam.index)


# ------------------------------------------------------------------------------------------------ cohorts and metrics
EUROPE = {"EP", "DE", "FR", "GB", "IT", "ES", "AT", "CH", "NL", "SE", "DK", "FI", "BE", "NO", "PL", "CZ", "PT", "IE"}


def office_group(first_office):
    """Office of first filing, grouped: CN, US, JP, KR, Europe, other (PCT-first, other offices, unknown)."""
    o = first_office.fillna("").str.strip()
    return np.where(o.isin(["CN", "US", "JP", "KR"]), o, np.where(o.isin(EUROPE), "Europe", "other"))


def cohort_target(values, year, office, top=0.20, min_cohort=30):
    """y = 1 if the family is strictly above the (1-top) quantile of its cohort and has at least one citation.
    Cohort = priority year x office of first filing (citation habits differ by office as much as by year: in our
    training years 22% of CN-first and 29% of US-first families pass a year-only threshold, 4-8% of JP-, KR- or
    DE-first ones); cohorts smaller than `min_cohort` fall back to the priority year (tutorial 50, 6.3)."""
    df = pd.DataFrame({"v": values, "y": year, "o": office})
    q_yo = df.groupby(["y", "o"]).v.transform(lambda s: s.quantile(1 - top))
    n_yo = df.groupby(["y", "o"]).v.transform("count")
    q_y = df.groupby("y").v.transform(lambda s: s.quantile(1 - top))
    thr = q_yo.where(n_yo >= min_cohort, q_y)
    return ((df.v > thr) & (df.v > 0)).astype(float).where(df.v.notna())


def metrics(y, score, k=0.10):
    """Average precision (the tutorial's headline metric for a rare class), ROC AUC, precision in the top k and lift."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y); s = np.asarray(score, dtype=float)
    n = max(1, int(round(k * len(s))))
    top = np.lexsort((np.random.default_rng(0).random(len(s)), -s))[:n]     # ties broken at random
    return {"AP": average_precision_score(y, s), "ROC AUC": roc_auc_score(y, s),
            f"precision top {int(k * 100)}%": y[top].mean(), "lift top 10%": y[top].mean() / y.mean()}
