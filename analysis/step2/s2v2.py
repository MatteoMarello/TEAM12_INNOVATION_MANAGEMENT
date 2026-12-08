"""Team 12 · Step 2 v2 · Competitive landscape of utility-scale electricity storage (client: Enel).

Revision of Amir's Step 2 (tutorial 1/11, Prof. Ascione). What changes:
  1. Who is the applicant: three-layer entity resolution (entity.py, groups.py) instead of legal-form stripping
     (recall 0.002 on the course gold standard). State Grid alone was split across 300+ names.
  2. Country and type of each applicant: 70% of PATSTAT person countries are empty (most Chinese applicants);
     filled from the corporate group, then from the priority office of the applicant's families. UNKNOWN
     psn_sector values are classified from the name.
  3. Period: the team's analysis window is 2020-2023 (priority years). Concentration, top applicants and
     entrants are measured on it; trends use 2000-2023; subfields compare 2016-2019 with 2020-2023.
  4. Subfields: CPC subgroup growth is distorted by the 2026 H02J revision (new indexing codes H02J2101/2103
     and new subgroups appear almost only on families from 2020 on). Growth is therefore measured on
     (a) technology segments defined by text and stable CPC codes and (b) CPC main groups, with the
     revision-affected symbols flagged.
Everything is pure pandas on the TIP export (apps, persons) and the Step 0 dataset; no new retrieval.
"""
import re
import numpy as np
import pandas as pd
from scipy import stats

import entity as E
from groups import GROUPS
from segments import SEGMENTS, segments, growth_table, cpc_main_groups, REVISED  # noqa: F401 (re-exported)

WINDOW = (2020, 2023)        # analysis window (team decision, 8 Dec 2026)
HISTORY = (2000, 2023)       # trends and first appearance
PAST = (2016, 2019)          # comparison period for growth (same length as the window)
STATE_OWNED_TAG = "state-owned"


# ------------------------------------------------------------------------------------------- families
def family_calendar(apps):
    """Priority year = earliest filing year over patent-of-invention members (tutorial 02 rule);
    priority office = office of the earliest filing (earliest_filing_id) when it is a member."""
    a = apps[apps.ipr_type.str.strip() == "PI"].copy()
    for c in ["earliest_filing_year", "earliest_publn_year", "appln_filing_year"]:
        a.loc[a[c] >= 9999, c] = np.nan
    fam = a.groupby("docdb_family_id").agg(year=("earliest_filing_year", "min"),
                                           first_publn_year=("earliest_publn_year", "min")).reset_index()
    first = a[a.appln_id == a.earliest_filing_id].sort_values("appln_filing_year").drop_duplicates("docdb_family_id")
    fallback = a.sort_values(["appln_filing_year", "appln_id"]).drop_duplicates("docdb_family_id")
    po = fallback.set_index("docdb_family_id").appln_auth.str.strip()
    po.update(first.set_index("docdb_family_id").appln_auth.str.strip())
    fam["priority_office"] = fam.docdb_family_id.map(po)
    return fam


# ------------------------------------------------------------------------------------------- entities
def compile_groups():
    return [(g, re.compile(p), t, c, ev) for g, p, t, c, ev in GROUPS]


def _strip_place(key):
    toks = key.split(); i = 0
    while i < len(toks) - 1 and toks[i] in E.GENERIC:
        i += 1
    return " ".join(toks[i:])


def same_brand_aliases(p, ap, min_co=3, min_share=0.8):
    l2 = p[p.rule.str.startswith("layer 2")]
    brand = pd.Series({e: _strip_place(e) for e in l2.entity.unique()})
    brand = brand[brand.duplicated(keep=False) & brand.str.len().ge(3)]
    if brand.empty:
        return {}
    ll = ap.merge(p[p.entity.isin(brand.index)][["person_id", "entity"]], on="person_id")[["docdb_family_id", "entity"]].drop_duplicates()
    n = ll.groupby("entity").size()
    pr = ll.merge(ll, on="docdb_family_id"); pr = pr[pr.entity_x < pr.entity_y]
    pr = pr[pr.entity_x.map(brand).values == pr.entity_y.map(brand).values]
    co = pr.groupby(["entity_x", "entity_y"]).size().rename("co").reset_index()
    co = co[(co.co >= min_co) & (co.co / np.minimum(co.entity_x.map(n), co.entity_y.map(n)) >= min_share)]
    alias = {}
    for x, y in zip(co.entity_x, co.entity_y):
        keep, drop = (x, y) if n[x] >= n[y] else (y, x)
        while keep in alias:
            keep = alias[keep]
        if drop != keep:
            alias[drop] = keep
    return alias


def resolve(persons, fam):
    """persons (TIP export) -> person-level mapping and family x entity links for applicants of PI members."""
    groups = compile_groups()
    ap = persons[persons.applt_seq_nr > 0].copy()
    p = ap.drop_duplicates("person_id")[["person_id", "psn_id", "psn_name", "psn_sector", "person_ctry_code",
                                        "han_id", "han_name"]].copy()
    p["clean"] = p.psn_name.map(E.clean_name)
    p["type_name"] = [E.infer_type(s, c) for s, c in zip(p.psn_sector, p.clean)]
    p["brand_key"] = [E.brand_key(c, t == "firm") for c, t in zip(p.clean, p.type_name)]
    rule, group_type, group_ctry, evidence, ent = [], [], [], [], []
    declared_person = (p.psn_sector.fillna("").str.upper().eq("INDIVIDUAL")      # PATSTAT says person, or "SURNAME, GIVEN" form
                       | (p.type_name.eq("individual") & p.psn_name.fillna("").str.contains(",")
                          & ~p.psn_name.fillna("").str.upper().str.contains(E.COMPANY_FORM.pattern.replace("(", "(?:"), regex=True))).tolist()
    for c, k, person in zip(p.clean, p.brand_key, declared_person):
        hit = None if person else next(((g, t, ct, ev) for g, rx, t, ct, ev in groups if rx.search(c)), None)
        if hit:
            ent.append(hit[0]); rule.append("layer 3 · sector group"); group_type.append(hit[1]); group_ctry.append(hit[2]); evidence.append(hit[3])
        else:
            ent.append(k if k else ("PSN:" + str(c))); rule.append("layer 2 · brand key" if k != c else "layer 2 · cleaned name")
            group_type.append(None); group_ctry.append(None); evidence.append("")
    p["entity"] = ent; p["rule"] = rule; p["group_type"] = group_type; p["group_country"] = group_ctry; p["evidence"] = evidence
    p = p[p.entity.str.strip().ne("")]
    # layer 2c · the same brand registered in two cities (BEIJING BORUI DINGNENG / CHANGSHA BORUI DINGNENG) is one entity when the
    # two names also co-apply on >= 80% of the smaller one's families (>= 3 families): name evidence + ownership evidence
    alias = same_brand_aliases(p, ap)
    if alias:
        hit = p.entity.isin(alias.keys())
        p.loc[hit, "rule"] = "layer 2 · same brand + co-applicant"; p.loc[hit, "entity"] = p.loc[hit, "entity"].map(alias)
    links = (ap.merge(p[["person_id", "entity"]], on="person_id")[["docdb_family_id", "entity"]]
             .drop_duplicates().merge(fam[["docdb_family_id", "year", "priority_office"]], on="docdb_family_id"))
    # ----- entity attributes
    t = p.groupby("entity").agg(group_type=("group_type", "first"), group_country=("group_country", "first"))
    t["type"] = t.group_type.fillna(p.groupby("entity").type_name.agg(lambda s: s.value_counts().index[0]))
    ctry_person = (p.assign(c=p.person_ctry_code.fillna("").str.strip()).query("c != ''")
                   .groupby("entity").c.agg(lambda s: s.value_counts().index[0]))
    national = links[~links.priority_office.isin(["EP", "WO", "", None])]
    ctry_office = national.groupby("entity").priority_office.agg(lambda s: s.value_counts().index[0])
    t["country"] = t.group_country.fillna(ctry_person).fillna(ctry_office).fillna("")
    t["country_source"] = np.where(t.group_country.notna(), "corporate group",
                          np.where(t.index.isin(ctry_person.index), "PATSTAT person country",
                          np.where(t.index.isin(ctry_office.index), "priority office of its families", "unknown")))
    t["state_owned"] = t.type.str.contains(STATE_OWNED_TAG)
    t["type_simple"] = t.type.str.replace(" (state-owned)", "", regex=False)
    t["names"] = p.groupby("entity").psn_name.nunique()
    # readable label: the group name, or the most frequent cleaned name among the entity's persons
    common = (ap.merge(p[["person_id", "entity", "clean"]], on="person_id").groupby(["entity", "clean"]).docdb_family_id.nunique()
              .rename("n").reset_index().sort_values(["entity", "n"], ascending=[True, False]).drop_duplicates("entity").set_index("entity").clean)
    t["display_name"] = np.where(t.index.isin([g[0] for g in GROUPS]), t.index, common.reindex(t.index).fillna(pd.Series(t.index, index=t.index)))
    return p, links, t.drop(columns=["group_type", "group_country"])


# ------------------------------------------------------------------------------------------- measures
def lorenz(x):
    x = np.sort(np.asarray(x, float)); return np.arange(len(x) + 1) / len(x), np.r_[0, np.cumsum(x) / x.sum()]


def measures(x):
    """Six measures of Liston-Heyes & Pilkington (2004), as in tutorial 11 (same code as Amir's step2.py)."""
    x = np.asarray(x, float); x = x[x > 0]
    s = np.sort(x / x.sum())[::-1]; hh = (s * s).sum(); a, b = lorenz(x); f = pd.Series(x).value_counts().sort_index()
    l = p = r2 = np.nan
    if len(f) >= 3 and np.allclose(x, np.round(x)):
        fit = stats.linregress(np.log(f.index), np.log(f.values)); l, p, r2 = fit.slope, fit.pvalue, fit.rvalue ** 2
    return dict(applicants=len(x), credits=x.sum(), HH=hh, CR4_pct=100 * s[:4].sum(), CR8_pct=100 * s[:8].sum(),
                effective_n=1 / hh, CV=x.std(ddof=1) / x.mean(), Gini=1 - 2 * np.sum(np.diff(a) * (b[1:] + b[:-1]) / 2),
                Lotka_L=l, Lotka_p=p, Lotka_R2=r2)


def credits(links, key="entity", fractional=False):
    l = links.drop_duplicates(["docdb_family_id", key]).copy()
    l["w"] = 1 / l.groupby("docdb_family_id")[key].transform("size") if fractional else 1.0
    return l.groupby(key).w.sum()


