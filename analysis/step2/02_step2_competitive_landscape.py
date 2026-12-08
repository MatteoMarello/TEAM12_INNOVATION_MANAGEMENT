# %% [markdown]
# # Team 12 · Step 2 · Competitive landscape
# **Utility-scale electricity storage · client Enel · PATSTAT PROD · analysis window 2020–2023**
#
# Revision of Amir's Step 2, which follows Prof. Ascione's tutorial `tutorial_1/11_competitive_landscape.ipynb`. The deck questions (kick-off slide, Step 2):
#
# | Question | Where |
# |---|---|
# | Who is the applicant? (the "name game") | §2 |
# | How concentrated is the field, and is it consolidating? | §3 |
# | Who are the incumbents, the entrants and the emerging players? | §4 |
# | Where are the applicants? | §5 |
# | Which subfields grow fastest, and who leads each one? | §6 |
# | Which political, economic, social and technological forces shape the field? (PEST) | §7 |
#
# **What changed compared with Amir's version, and why**
#
# | Problem in v1 | Effect | Fix |
# |---|---|---|
# | Names merged only by dropping legal forms (recall 0.007 on the course gold standard) | State Grid split over 1,100+ names; CR4/HHI and the top-applicant table wrong | entity resolution in three layers (§2), tested on the gold standard **and** on a blind audit of 160 merged pairs; HAN and co-applicant audits |
# | 70% of PATSTAT person countries empty (most Chinese applicants) | country analyses biased towards non-Chinese applicants | country from corporate group → PATSTAT → priority office of the applicant's families |
# | `psn_sector = UNKNOWN` for 20% of applicants | research institutes counted as firms, firms as "unknown" | type inferred from the name; state-owned groups flagged |
# | Window 2000–2023, split 2015 | not the team's period | **window 2020–2023**; trends 2000–2023; growth 2016–19 → 2020–23 |
# | Subfield growth on CPC subgroups | the 2026 H02J revision creates "new" codes used almost only from 2020 → fake growth | growth on validated technology segments and on CPC main groups without revised symbols |
#
# Data: the 57,283 Step-0 families; applications and applicants from PATSTAT PROD on TIP (`../tip/01_tip_extract_s23.py`). Raw exports stay in `../data_private` (not published).

# %%
import sys, json, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats
from IPython.display import display, Markdown
sys.path[:0] = ["../common", "."]
import entity as E, s2v2 as S
warnings.filterwarnings("ignore", category=UserWarning)

DATA, OUT = Path("../data_private"), Path("outputs"); OUT.mkdir(exist_ok=True)
W0, W1 = S.WINDOW; H0, H1 = S.HISTORY; P0, P1 = S.PAST
NAVY, ORANGE, BLUE, GREEN, GREY, LIGHT = "#002B49", "#EF7B00", "#4F7CA3", "#408C75", "#4A5A6A", "#D9E1E8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 110})
pd.set_option("display.max_colwidth", 60); pd.set_option("display.width", 200)

apps = pd.read_csv(DATA / "apps.csv.gz", low_memory=False)
persons = pd.read_csv(DATA / "persons.csv.gz", low_memory=False)
step0 = pd.read_csv(DATA / "step0_primary_min.csv.gz")
first_ever = pd.read_csv(DATA / "first_ever.csv")

fam = S.family_calendar(apps).merge(step0[["docdb_family_id", "final_label", "p_relevant", "cpc_codes"]], on="docdb_family_id", how="right")
pi = set(apps.loc[apps.ipr_type.str.strip() == "PI", "appln_id"])
persons = persons[persons.appln_id.isin(pi)]
n_win, n_past = fam.year.between(W0, W1).sum(), fam.year.between(P0, P1).sum()
print(f"{len(fam):,} families · {n_win:,} with priority year {W0}-{W1} · {n_past:,} in {P0}-{P1}")

# %% [markdown]
# ## 2 · Who is the applicant? Entity resolution
# Tutorial 11 (§2.1–2.4): if the spellings and subsidiaries of one firm are counted apart, **every concentration measure is wrong**.
#
# | Layer | What it does | Scope |
# |---|---|---|
# | 1 · PSN | PATSTAT standardised name (EPO / KU Leuven) | every person |
# | 2a · Cleaning | NFKC (full-width Japanese/Chinese), accents, punctuation, legal forms of many countries | every name |
# | 2b · Brand key | organisations: leading tokens up to the first distinctive one (SUNGROW ENERGY STORAGE TECHNOLOGY → SUNGROW). Generic and **place** tokens (STATE, CHINA, JIANGSU, HUIZHOU…) never form a key alone. Brands shared by independent firms (Mitsubishi, Sumitomo, Toyota, Hyundai, Murata, Nissan…) keep two tokens. Universities, institutes and persons keep their full name | any sector |
# | 2c · Same brand + co-applicant | the same brand registered in two cities is one entity only if the two names also co-apply on ≥ 80% of their families | any sector |
# | 3 · Corporate groups | verified groups of this sector, each with a public source (`../common/groups.py`): State Grid + provincial companies + NARI; China Electrical Equipment Group (XJ, Pinggao: left State Grid in Sept 2021); China Southern Power Grid; Huaneng; Toyota Motor + PPES; … | this sector |
#
# ### 2.1 Test on the course gold standard (`PATSTAT_500_label_datav4.csv`, tutorial 11 §2.4)

# %%
spec = importlib.util.spec_from_file_location("v1", "step2_v1_amir.py"); v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
gold = pd.read_csv(DATA / "PATSTAT_500_label_datav4.csv").dropna()
clean = gold.comp.map(E.clean_name)
key = clean.map(lambda c: E.brand_key(c, True))
shared = gold.groupby("Group").comp.transform(lambda s: s.map(E.clean_name).str.split().str[0].isin(E.KEIRETSU).mean() > .5)
_k = E.KEIRETSU; E.KEIRETSU = set(); key_brand = clean.map(lambda c: E.brand_key(c, True)); E.KEIRETSU = _k
bench = pd.DataFrame({
    "v1 · legal-form dictionary": E.pair_metrics(gold.Group, gold.comp.map(lambda s: v1.clean_name(s, "dictionary"))),
    "v2 · cleaning only (2a)": E.pair_metrics(gold.Group, clean),
    "v2 · brand key (2b), as used": E.pair_metrics(gold.Group, key),
    "v2 · brand key, shared brands NOT split": E.pair_metrics(gold.Group, key_brand),
    f"v2 · brand key, gold groups without shared brands ({(~shared).sum():,} names)": E.pair_metrics(gold.Group[~shared], key[~shared]),
}).T
bench.to_csv(OUT / "2_1_name_benchmark.csv"); bench.round(3)

# %% [markdown]
# **Reading.** v1 merges almost nothing (recall 0.007). Our brand key reaches **precision 0.97** and **F1 0.93 on the 2,812 gold names that do not belong to a shared brand**. On the full gold standard F1 is 0.81, because the course labels put whole keiretsu and chaebol under one group (Mitsubishi Electric + Mitsubishi Heavy + Mitsubishi Chemical; Toyota Motor + Toyota Tsusho + Toyota Boshoku; every Hyundai). We split them **on purpose**: they are separately listed companies, and Enel can partner with or buy Mitsubishi Electric, not "Mitsubishi". Merging them (row 4, F1 0.92) is kept as a sensitivity in §3.2.
#
# ### 2.2 Apply the layers to the sector

# %%
p, links, ent = S.resolve(persons, fam)
print(f"{p.person_id.nunique():,} applicant persons · {p.psn_id.nunique():,} PSN names → {p.entity.nunique():,} entities")
display(p.rule.value_counts().to_frame("persons"))
log = (p[p.rule.str.startswith("layer 3")].groupby("entity").agg(names=("psn_name", "nunique"), example_names=("psn_name", lambda s: " | ".join(sorted(set(s))[:4])), evidence=("evidence", "first"))
       .join(links.groupby("entity").docdb_family_id.nunique().rename("families_all_years")).sort_values("families_all_years", ascending=False))
log.to_csv(OUT / "2_2_group_merge_log.csv")
# Public files list organisations only: names of individual applicants are personal data. An entity is published when one of
# its names carries a company or research-body form, or it is a verified group; "SURNAME, GIVEN" names are never published.
after_comma = p.psn_name.fillna("").str.upper().str.extract(r"^[^,]+,([^,]+)$")[0].fillna("")
person_like = p.psn_name.fillna("").str.match(r"^[^,]+, ?[^,]+$") & ~after_comma.str.contains(r"\b(?:LLC|LTD|INC|CO|CORP|CORPORATION|LIMITED|GMBH|PLC|LP|LLP|KG)\b")
org_ev = (p.psn_name.fillna("").str.upper().str.contains(E.COMPANY_FORM.pattern.replace("(", "(?:")) | p.clean.fillna("").str.contains(E.RESEARCH_BODY)
          | p.rule.str.startswith("layer 3")) & ~person_like
PUBLIC = set(p.loc[org_ev, "entity"])
p[org_ev][["psn_id", "psn_name", "clean", "entity", "rule"]].drop_duplicates().to_csv(OUT / "2_2_applicant_mapping_organisations.csv", index=False)
log.head(15)

# %% [markdown]
# ### 2.3 Are the merges right? Three audits
# **(a) Blind audit of 160 merged pairs.** We drew 80 random pairs of different names merged by layer 3 and 80 merged by layer 2, and an independent reviewer (who did not write the rules) judged each pair *same company / different / unsure*. Before the fixes, layer 3 was right in 72/80 pairs (90%; 95% excluding *unsure*) and layer 2 in 59/80 (74%). Almost every layer-2 error had one cause, **a city name left alone as the brand** (HUIZHOU, SUQIAN, WENZHOU…), and layer 3 had three: Toyota Industries and a person named Toyota merged into Toyota Motor, Chengdu Xingyu Rongke merged into Dalian Rongke. All were fixed (place tokens, Toyota split, tighter regexes). The table re-checks the same 160 pairs with the final rules.

# %%
audit = pd.read_csv(DATA / "validation/audit_pairs_key.csv").merge(pd.read_csv(DATA / "validation/audit_pairs_judged.csv"), on="pair_id")
name2ent = p.drop_duplicates("psn_name").set_index("psn_name").entity
audit["merged_now"] = audit.name_a.map(name2ent).eq(audit.name_b.map(name2ent))
before = pd.crosstab(audit.layer, audit.verdict)
after = pd.crosstab(audit[audit.merged_now].layer, audit[audit.merged_now].verdict)
aud = pd.concat({"judged pairs (merged before the fixes)": before, "pairs still merged with the final rules": after}, axis=1).fillna(0).astype(int)
for c in ["judged pairs (merged before the fixes)", "pairs still merged with the final rules"]:
    aud[(c, "precision (SAME / all)")] = (aud[(c, "SAME")] / aud[c].sum(axis=1)).round(2)
aud.to_csv(OUT / "2_3a_blind_pair_audit.csv"); aud

# %% [markdown]
# **Reading.** After the fixes every pair judged *different* is split; of the 135 pairs still merged, 130 were judged *same* (**precision 0.96**: 0.97 in layer 3, 0.95 in layer 2) and 5 *unsure* (Hunan Huada, Anhui Conch, a 50/50 Guodian joint venture, and ESS Technology, which the co-applicant check in (c) shows to be ESS Tech). Only one true pair was split (a typo variant of a Yueyang firm): the fixes cost almost no recall.
#
# **(b) HAN check.** The OECD HAN harmonises applicant names independently of us. HAN ids that our entities split are either our under-merges (fixed: GE / GENERAL ELECTRIC, Fraunhofer, CEA, IFPEN, Asahi Kasei, Form Energy) or HAN errors that we keep apart on purpose (KAIST ≠ KIST, Mitsubishi Electric ≠ Mitsubishi Heavy).

# %%
h = persons[persons.applt_seq_nr > 0][["person_id", "han_id", "han_name"]].drop_duplicates("person_id").merge(p[["person_id", "entity", "type_name"]], on="person_id")
h = h[h.han_id.fillna(0).gt(0) & ~h.type_name.eq("individual")]
han = h.groupby("han_id").agg(entities=("entity", "nunique"), han_name=("han_name", "first"), our_entities=("entity", lambda s: " | ".join(sorted(set(s))[:4])))
fam_han = persons[persons.applt_seq_nr > 0][["docdb_family_id", "han_id"]].drop_duplicates().groupby("han_id").docdb_family_id.nunique()
han_split = han[han.entities > 1].assign(families=fam_han).sort_values("families", ascending=False)
print(f"{len(han):,} HAN ids of organisations · {len(han_split)} split over several of our entities · "
      f"{100 * han_split.families.sum() / fam_han.reindex(han.index).sum():.1f}% of HAN family links")
han_split.head(12).to_csv(OUT / "2_3b_han_conflicts_top.csv"); han_split.head(12)

# %% [markdown]
# **(c) Co-applicant check.** Two organisations that file together on almost all their families are often parent and subsidiary. This is how we found that *Taixing Energy Solutions* is the Chinese name of Prime Planet Energy & Solutions (Toyota's battery JV) and that *ESS Technology* is ESS Tech. Pairs that co-apply on ≥ 80% of the smaller one's families (≥ 5 families) and are not merged are listed for review; we merge them only with a public ownership source (rule 2c merges same-brand names automatically).

# %%
ll = links[["docdb_family_id", "entity"]].drop_duplicates()
org = ent.index[~ent.type_simple.isin(["individual"]) & ~ent.index.str.contains("UNIVERSIT|INSTITUT|ACADEM|COLLEGE")]
ll = ll[ll.entity.isin(org)]; nn = ll.groupby("entity").size()
pr = ll.merge(ll, on="docdb_family_id"); pr = pr[pr.entity_x < pr.entity_y]
co = pr.groupby(["entity_x", "entity_y"]).size().rename("co_families").reset_index()
co["share_of_smaller"] = co.co_families / np.minimum(co.entity_x.map(nn), co.entity_y.map(nn))
review = co[(co.co_families >= 5) & (co.share_of_smaller >= .8)].sort_values("co_families", ascending=False)
review = review[review.entity_x.isin(PUBLIC) & review.entity_y.isin(PUBLIC)]; review.to_csv(OUT / "2_3c_coapplicant_review.csv", index=False)
print(f"{len(review)} organisation pairs to review; the largest:"); review.head(12).round(2)

# %% [markdown]
# Most remaining pairs are a grid company with a small local partner (State Grid with Zhejiang Zhongxin, Hubei Fangyuan…; CTG with Anhui Yousai). Ownership of these partners is not public, so they stay separate; the effect on concentration is negligible because the families are already counted for the group.
#
# ### 2.4 Impact: the window counted with v1 names and with the final entities

# %%
a_pi = persons[persons.applt_seq_nr > 0][["docdb_family_id", "psn_name"]].drop_duplicates().merge(fam[["docdb_family_id", "year"]], on="docdb_family_id")
a_pi["v1"] = a_pi.psn_name.map(lambda s: v1.clean_name(s, "dictionary"))
win_v1 = a_pi[a_pi.year.between(W0, W1)].drop_duplicates(["docdb_family_id", "v1"])
win = links[links.year.between(W0, W1)]
top_v1 = win_v1.groupby("v1").docdb_family_id.nunique().nlargest(10); top_v2 = win.groupby("entity").docdb_family_id.nunique().nlargest(10)
cmp_ = pd.DataFrame({"v1 name": top_v1.index, "v1 families": top_v1.values, "entity": top_v2.index, "families": top_v2.values}, index=range(1, 11))
cmp_.to_csv(OUT / "2_4_top10_v1_vs_v2.csv"); cmp_

# %% [markdown]
# ### 2.5 Country and type of each entity
# PATSTAT leaves the person country empty for most Chinese applicants, so v1 (and Luca's Step 1) saw "Unknown" for 60–70% of the families. Country now comes from the corporate group, then PATSTAT, then the **priority office** of the entity's families (where the invention was first filed: the applicant's origin, tutorial 02 §9).

# %%
in_win = ent.loc[win.entity.unique()]
display(pd.concat([in_win.country_source.value_counts(normalize=True).mul(100).round(1).rename("% of entities 2020-23"),
                   win.merge(ent[["country_source"]], left_on="entity", right_index=True).drop_duplicates(["docdb_family_id", "country_source"])
                   .country_source.value_counts(normalize=True).mul(100).round(1).rename("% of family links")], axis=1))
in_win.type.value_counts().to_frame("entities 2020-23")

# %% [markdown]
# ## 3 · How concentrated is the field, and is it consolidating?
# ### 3.1 The six measures of Liston-Heyes & Pilkington (2004), tutorial 11 §3
# Full counting (a co-owned family counts once for each owner), fractional counting as a check.

# %%
firm = lambda l: l[l.entity.map(ent.type_simple).eq("firm")]
rows = []
for label, l in [("v1 names", win_v1.rename(columns={"v1": "entity"})), ("final entities", win), ("final entities, firms only", firm(win))]:
    for frac in [False, True]:
        rows.append({"count": label, "counting": "fractional" if frac else "full", **S.measures(S.credits(l, "entity", frac))})
conc = pd.DataFrame(rows).set_index(["count", "counting"]); conc.to_csv(OUT / "3_1_concentration_2020_23.csv")
conc[["applicants", "HH", "effective_n", "CR4_pct", "CR8_pct", "Gini", "CV", "Lotka_L"]].round(4)

# %% [markdown]
# ### 3.2 How robust is this? Sensitivity of CR4 and HHI to every choice we made

# %%
def conc_row(label, l):
    c = S.credits(l); m = S.measures(c); top = c.nlargest(4)
    return {"variant": label, "applicants": m["applicants"], "HHI": m["HH"], "CR4_pct": m["CR4_pct"], "top_1": top.index[0], "top_1_share_pct": 100 * top.iloc[0] / c.sum()}
core = set(fam.loc[fam.final_label == "CORE", "docdb_family_id"]); sure = set(fam.loc[fam.p_relevant >= .9, "docdb_family_id"])
so = set(ent.index[ent.state_owned])
_k = E.KEIRETSU; E.KEIRETSU = set(); _, links_brand, _ = S.resolve(persons, fam); E.KEIRETSU = _k
sg_old = win.entity.replace({"CHINA ELECTRICAL EQUIPMENT GROUP": "STATE GRID CORPORATION OF CHINA"})
sens = pd.DataFrame([
    conc_row("baseline: all applicants, full counting", win),
    {**conc_row("fractional counting", win), **{k: v for k, v in zip(["HHI", "CR4_pct"], [S.measures(S.credits(win, "entity", True))[k] for k in ["HH", "CR4_pct"]])}},
    conc_row("CORE families only", win[win.docdb_family_id.isin(core)]),
    conc_row("high-confidence families (p ≥ 0.9)", win[win.docdb_family_id.isin(sure)]),
    conc_row("firms only (no universities, public bodies)", firm(win)),
    conc_row("without state-owned groups", win[~win.entity.isin(so)]),
    conc_row("shared brands merged (gold-standard convention)", links_brand[links_brand.year.between(W0, W1)]),
    conc_row("XJ/Pinggao kept in State Grid (pre-2021 ownership)", win.assign(entity=sg_old)),
]).set_index("variant")
sens.to_csv(OUT / "3_2_concentration_sensitivity.csv"); sens.round(4)

# %% [markdown]
# **Reading.** By antitrust standards the field is **unconcentrated** in every variant (HHI ≤ 0.05, far below 0.15), but it has **one dominant actor: State Grid** (17% of 2020–23 families, 14% of family credits). Three variants change the picture and matter for Enel:
# - **without the state-owned groups** the field is fragmented (CR4 8%, HHI 0.003): no private firm controls the technology;
# - in **CORE families** (the storage devices themselves) concentration is much lower (CR4 15%) and the leader is the Chinese Academy of Sciences: the grid companies' weight sits in *enabling* inventions (grid control, conversion);
# - **among firms only** State Grid's weight grows (21%, CR4 32%), because universities and institutes drop out.
#
# Our modelling choices (fractional counting, shared brands, XJ/Pinggao ownership) move CR4 by less than 0.5 points.
#
# ### 3.3 Is the field consolidating? Rolling windows and a trend test

# %%
hist = links[links.year.between(H0, H1)]
roll = pd.DataFrame([{"end": e, **S.measures(S.credits(hist[hist.year.between(e - 2, e)]))} for e in range(H0 + 2, H1 + 1)]).set_index("end")
annual = pd.DataFrame([{"year": y, **S.measures(S.credits(hist[hist.year == y]))} for y in range(2005, H1 + 1)]).set_index("year")
annual_firms = pd.DataFrame([{"year": y, **S.measures(S.credits(hist[(hist.year == y) & ~hist.entity.isin(so)]))} for y in range(2005, H1 + 1)]).set_index("year")
trend = []
for lab, d in [("all applicants", annual), ("without state-owned groups", annual_firms)]:
    for k in ["HH", "CR4_pct", "Gini"]:
        tau, pval = stats.kendalltau(d.index, d[k]); sl = stats.linregress(d.index, d[k])
        trend.append({"series": lab, "measure": k, "Mann-Kendall tau": tau, "p-value": pval, "OLS slope per year": sl.slope})
trend = pd.DataFrame(trend).set_index(["series", "measure"]); trend.to_csv(OUT / "3_3_trend_tests_2005_2023.csv")
roll.to_csv(OUT / "3_3_concentration_rolling.csv")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for a, k, t in zip(ax, ["HH", "CR4_pct", "effective_n"], ["HHI", "CR4 (%)", "Equivalent number of firms (1/HHI)"]):
    a.plot(roll.index, roll[k], color=NAVY, marker="o", ms=3); a.axvspan(W0 - 0.5, W1 + 0.5, color=LIGHT); a.set_title(t); a.set_xlabel("last year of the 3-year window")
fig.suptitle("Inventive concentration over time (full counting)", x=0.01, ha="left", fontweight="bold"); fig.tight_layout(); fig.savefig(OUT / "3_3_concentration_rolling.png", dpi=160); plt.show()
display(roll.loc[[2005, 2010, 2015, 2019, 2023], ["applicants", "HH", "CR4_pct", "effective_n", "Gini"]].round(4)); trend.round(4)

# %% [markdown]
# **Reading.** Concentration rises steadily from about 2010 (Mann-Kendall test on annual values, 2005–2023: tau 0.72 for HHI and 0.78 for CR4, p < 0.001): the field is **consolidating around the Chinese grid and power groups**, while the number of applicants keeps growing (Gini rises too: many small entrants, a few very large filers). **Without the state-owned groups there is no consolidation**: HHI shows no trend (tau 0.12, p = 0.49) and CR4 only a weak one. The private part of the field stays open and fragmented, which is good news for an acquirer: no private firm has locked up the technology.

# %%
fig, ax = plt.subplots(figsize=(5.5, 5.2)); ax.plot([0, 1], [0, 1], ls="--", color=GREY)
for lab, l, c in [("all applicants", win, NAVY), ("firms", firm(win), ORANGE)]:
    a_, b_ = S.lorenz(S.credits(l)); ax.plot(a_, b_, color=c, label=lab)
ax.set(xlabel="cumulative share of applicants", ylabel="cumulative share of family credits", title=f"Lorenz curve, {W0}-{W1}"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "3_3_lorenz.png", dpi=160); plt.show()

# %% [markdown]
# ## 4 · Incumbents, entrants and emerging players
# **Incumbent**: first family in the sector before 2020. **Entrant**: first family in 2020–2023 (first appearance over all observed years, so a firm active in the 1990s is not an entrant). **New to patenting**: first patent of the entity in *any* field (`first_ever.csv`, all PSN ids of the entity). **Acquirable** = private or listed firm; state-owned groups, universities and public bodies can be partners at most.

# %%
first_sector = links[links.year.between(1900, H1)].groupby("entity").year.min()
ever = p[["entity", "psn_id"]].drop_duplicates().merge(first_ever, on="psn_id", how="left").groupby("entity").first_patent_year.min()
nw = win.groupby("entity").docdb_family_id.nunique(); npast = links[links.year.between(P0, P1)].groupby("entity").docdb_family_id.nunique()
seg = pd.read_csv("../step1/outputs/family_segments.csv") if Path("../step1/outputs/family_segments.csv").exists() else None
if seg is None:
    txt = step0[["docdb_family_id", "cpc_codes"]].assign(text=(step0.appln_title.fillna("") + ". " + step0.appln_abstract.fillna("")).str.lower()); seg = S.segments(txt)
main_seg = (win.merge(seg, on="docdb_family_id").groupby(["entity", "segment"]).docdb_family_id.nunique().rename("n").reset_index()
            .sort_values(["entity", "n"], ascending=[True, False]).groupby("entity").head(2).groupby("entity").segment.agg(" + ".join))
top = ent.loc[nw.index, ["display_name", "type", "country", "country_source", "state_owned", "names"]].copy()
top["families_2020_23"] = nw; top["share_of_sector_pct"] = 100 * nw / n_win
top["families_2016_19"] = npast.reindex(top.index).fillna(0).astype(int)
top["growth_pct"] = 100 * (top.families_2020_23 / top.families_2016_19.replace(0, np.nan) - 1)
top["first_sector_year"] = first_sector.reindex(top.index).astype("Int64"); top["first_patent_ever"] = ever.reindex(top.index).astype("Int64")
top["status"] = np.where(top.first_sector_year < W0, "incumbent", "entrant")
top["acquirable"] = top.type.eq("firm") & ~(top.index + " " + top.display_name.fillna("")).str.contains(r"INSTITUTE|UNIVERSITY|ACADEMY|BUREAU|COMMISSION|DESIGN|POWER SUPPLY|ELECTRIC POWER (?:CO|COMPANY|RESEARCH)")
top["main_segments"] = main_seg.reindex(top.index)
top = top.sort_values("families_2020_23", ascending=False)
top[top.index.isin(PUBLIC)].to_csv(OUT / "4_top_applicants_2020_23.csv")
cols = ["display_name", "type", "country", "families_2020_23", "share_of_sector_pct", "families_2016_19", "growth_pct", "first_sector_year", "status"]
display(Markdown("**Top 20 applicants, 2020–2023**")); display(top[cols].head(20).round(1))
display(Markdown("**Top 20 acquirable firms (private or listed)**")); display(top[top.acquirable][cols + ["main_segments"]].head(20).round(1))
top[top.acquirable].head(30).to_csv(OUT / "4_top30_acquirable_firms_2020_23.csv")

# %% [markdown]
# **Reading.** The top 20 applicants are all Chinese: state-owned grid and power groups (State Grid 17% of 2020–23 families, China Southern Power Grid 4.5%, Huaneng 3.5%, up from 27 families in 2016–19), the Chinese Academy of Sciences and the energy universities. Among acquirable firms, **Toyota** (with its battery JV PPES) leads, followed by four fast-growing Chinese firms, **Sungrow, Huawei, CATL and Gree** (each ×4 to ×14 on 2016–19), then **Siemens, GS Yuasa and Hitachi** (stable) and **Sumitomo Electric, Panasonic, LG and Rongke** (falling). The ranking is by volume only; Step 3 asks which of these portfolios are worth most.
#
# ### 4.1 Emerging players (client question 3)
# Two lists for the deck: **young firms** (first patent in any field in 2015 or later, ≥ 5 families in 2020–23) and **fast-growing established firms** (≥ 20 families in 2020–23, at least doubling on 2016–19). Both acquirable only. Step 3 scores them on value, not just volume.

# %%
young = top[top.acquirable & top.first_patent_ever.ge(2015) & top.families_2020_23.ge(5)]
fast = top[top.acquirable & top.families_2020_23.ge(20) & top.growth_pct.ge(100) & top.first_patent_ever.lt(2015)]
young[cols + ["first_patent_ever", "main_segments"]].to_csv(OUT / "4_1_young_firms.csv"); fast[cols + ["main_segments"]].to_csv(OUT / "4_1_fast_growing_firms.csv")
display(Markdown(f"**Young firms** ({len(young)})")); display(young[["display_name", "country", "families_2020_23", "first_patent_ever", "main_segments"]].head(15))
display(Markdown(f"**Fast-growing established firms** ({len(fast)})")); fast[["display_name", "country", "families_2020_23", "families_2016_19", "growth_pct", "main_segments"]].head(15).round(0)

# %% [markdown]
# **Reading.** Young firms are mostly Chinese specialists in the fast-growing non-battery technologies (China Tianying and Candela in gravity storage, Bairang and XECA in compressed air, Huachi in flywheels) and in system integration; the non-Chinese ones are **8me nova** (US storage developer) and **Liva Power Management Systems** (DE). The fast-growing established firms add Kehua (power conversion), DNP, Schaeffler and Denso. These lists feed Steps 3–5.
#
# ### 4.2 Entry and exit over time (tutorial 11 §3.3)

# %%
active = links[links.year.between(H0, H1)][["entity", "year"]].drop_duplicates()
active["new_sector"] = active.year.eq(active.entity.map(first_sector)); active["new_patenting"] = active.year.eq(active.entity.map(ever))
last_seen = links[links.year.between(H0, 2026)].groupby("entity").year.max()
active["last_seen"] = active.year.eq(active.entity.map(last_seen))
entry = active.groupby("year").agg(active=("entity", "size"), new_to_sector=("new_sector", "sum"), new_to_patenting=("new_patenting", "sum"), leaving=("last_seen", "sum"))
entry["disappearance_pct"] = 100 * entry.leaving / entry.active; entry.loc[entry.index > H1 - 3, ["leaving", "disappearance_pct"]] = np.nan
fl = links[links.year.between(H0, H1)].assign(new=lambda d: d.year.eq(d.entity.map(first_sector)))
entry["entrants_family_share_pct"] = 100 * fl.groupby(["year", "docdb_family_id"]).new.any().groupby("year").mean()
entry.to_csv(OUT / "4_2_entry_exit.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
entry[["active", "new_to_sector", "new_to_patenting"]].plot(ax=ax[0], color=[NAVY, ORANGE, BLUE]); ax[0].set_title("Active applicants and entrants per year")
entry[["entrants_family_share_pct", "disappearance_pct"]].plot(ax=ax[1], color=[ORANGE, GREY]); ax[1].set_ylim(0, 100); ax[1].set_title("Entrants' share of families · disappearance rate (%)")
for a in ax: a.axvspan(W0 - 0.5, W1 + 0.5, color=LIGHT, zorder=0); a.xaxis.set_major_locator(MaxNLocator(integer=True)); a.set_xlabel("priority year")
fig.tight_layout(); fig.savefig(OUT / "4_2_entry_exit.png", dpi=160); plt.show()
entry.loc[2016:2023].round(1)

# %% [markdown]
# **Reading.** Entry is massive (about 1,500 new applicants a year in 2022–23) and so is exit: more than half of each year's applicants never file again in the sector. Entrants hold a falling share of the families (36–38% in 2016–17, 26% in 2023): newcomers are many but small, while incumbents file more and more.
#
# ## 5 · Where are the applicants?
# Shares of 2020–23 families by applicant country (fractional), then the country comparison of tutorial 11 §4 (firms only, countries with ≥ 10 firms) and Kendall's tau-b between the six measures.

# %%
wc = win.merge(ent[["country"]], left_on="entity", right_index=True); wc["country"] = wc.country.replace("", "unknown")
wc = wc.drop_duplicates(["docdb_family_id", "country"]); wc["w"] = 1 / wc.groupby("docdb_family_id").country.transform("size")
ctry_share = (wc.groupby("country").w.sum() / wc.docdb_family_id.nunique() * 100).sort_values(ascending=False).rename("share_of_families_pct")
ctry_share.to_csv(OUT / "5_applicant_countries_2020_23.csv"); display(ctry_share.head(10).round(1).to_frame().T)
firms_w = firm(win).merge(ent[["country"]], left_on="entity", right_index=True); firms_w = firms_w[firms_w.country.ne("")]
cc = pd.DataFrame([{"country": c, "unique_families": z.docdb_family_id.nunique(), **S.measures(S.credits(z))} for c, z in firms_w.groupby("country")])
cc = cc[cc.applicants >= 10].set_index("country").sort_values("unique_families", ascending=False); cc.to_csv(OUT / "5_country_concentration.csv")
score = cc[["CV", "CR4_pct", "CR8_pct", "HH", "Lotka_L", "Gini"]].copy(); score["Lotka_L"] = -score.Lotka_L.abs()
tau = score.corr(method="kendall"); tau.to_csv(OUT / "5_kendall_tau_b.csv")
display(cc[["applicants", "unique_families", "CR4_pct", "HH", "Gini"]].head(10).round(3)); tau.round(2)

# %% [markdown]
# **Reading.** 80% of 2020–23 families have Chinese applicants. Within countries, China's firms are the most concentrated (CR4 41%, the state-owned groups), Japan, Korea and Germany are in between (CR4 33–38%: a few large industrial groups), and the **US is the most fragmented** (CR4 18%, Gini 0.47: many small firms and start-ups). As in tutorial 11, the measures fall into two families, top-share measures (CR4, CR8, HHI: tau 0.68–0.77) and inequality measures (CV, Gini: tau 0.92), which disagree on several countries.
#
# ## 6 · Which subfields grow fastest, and who leads them?
# ### 6.1 A warning on CPC codes: the 2026 H02J revision
# PATSTAT PROD carries today's CPC. The 2026 H02J revision created new subgroups and indexing codes (H02J 2101, 2103…) replacing H02J 2300; the new symbols sit almost only on families filed from 2020. Growth measured on them is a **classification artefact**.

# %%
cpc_long = step0[["docdb_family_id", "cpc_codes"]].assign(cpc=lambda d: d.cpc_codes.fillna("").str.split("|")).explode("cpc")[["docdb_family_id", "cpc"]]
cpc_long = cpc_long[cpc_long.cpc.fillna("").str.len() > 3]
mg = S.cpc_main_groups(cpc_long).merge(fam[["docdb_family_id", "year"]], on="docdb_family_id")
art = (mg[mg.revised_symbol & mg.year.between(2010, 2023)].drop_duplicates(["docdb_family_id"]).groupby("year").size()
       / fam[fam.year.between(2010, 2023)].groupby("year").size() * 100)
fig, ax = plt.subplots(figsize=(9, 3.2)); ax.bar(art.index, art.values, color=[ORANGE if y >= 2020 else GREY for y in art.index])
ax.set(title="Families carrying a symbol created or reshaped by the 2026 H02J revision", ylabel="% of families", xlabel="priority year"); ax.xaxis.set_major_locator(MaxNLocator(integer=True)); fig.tight_layout(); fig.savefig(OUT / "6_1_h02j_revision_artefact.png", dpi=160); plt.show()

# %% [markdown]
# ### 6.2 Technology segments (validated, robust to reclassification)
# Rules in `../common/segments.py`; validation on two blind samples in Step 1 §3.5 (precision ≥ 0.75 for all segments but pumped hydro; recall 0.70–1.00 for all segments but the small non-lithium class). These segments answer client question 2: which segments grow and which fade.

# %%
g = S.growth_table(seg, fam); g["role"] = g.index.map(dict((s[0], s[1]) for s in S.SEGMENTS))
g.to_csv(OUT / "6_2_segment_growth.csv")
sector_growth = 100 * (n_win / n_past - 1)
display(g.round(1))
fig, ax = plt.subplots(figsize=(11, 6))
for r, c in [("storage technology", NAVY), ("enabling function", ORANGE)]:
    z = g[g.role == r]; ax.scatter(z.families_2020_23, z.growth_pct, s=40 + z.share_2020_23_pct * 12, color=c, alpha=.75, label=r)
    for k, row in z.iterrows(): ax.annotate(k, (row.families_2020_23, row.growth_pct), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
ax.axhline(sector_growth, color=GREY, ls="--", lw=1); ax.text(ax.get_xlim()[1], sector_growth, " whole sector", va="bottom", ha="right", color=GREY, fontsize=9)
ax.set(xscale="log", xlabel=f"families {W0}-{W1} (log)", ylabel=f"growth vs {P0}-{P1} (%)", title="Technology segments: size and growth"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "6_2_segment_growth_map.png", dpi=160); plt.show()

# %% [markdown]
# **Reading.** The fastest-growing area is **grid control and energy management** (46% of families, +194%). Among storage technologies, **compressed/liquid air, flywheel/gravity, pumped hydro and thermal** grow faster than the sector, batteries grow more slowly (+71%), and **flow batteries, non-lithium chemistries and supercapacitors fade** (they lose 1–8 points of share). Hydrogen and safety grow fastest from small bases.
#
# ### 6.3 Who leads each segment, and how concentrated is it?

# %%
sw = win.merge(seg[["docdb_family_id", "segment"]], on="docdb_family_id")
lead = []
for s_, z in sw.groupby("segment"):
    c = z.groupby("entity").docdb_family_id.nunique().sort_values(ascending=False); nf = z.docdb_family_id.nunique()
    zc = z.merge(ent[["country"]], left_on="entity", right_index=True).drop_duplicates(["docdb_family_id", "country"])
    zc["w"] = 1 / zc.groupby("docdb_family_id").country.transform("size")
    cn = 100 * zc[zc.country == "CN"].w.sum() / nf
    fz = firm(z).groupby("entity").docdb_family_id.nunique().sort_values(ascending=False)
    lead.append({"segment": s_, "families_2020_23": nf, "CN_share_pct": cn, "CR4_pct": 100 * c.head(4).sum() / c.sum(),
                 "leaders": "; ".join(f"{ent.display_name.get(e, e)} ({v})" for e, v in c.head(3).items()),
                 "leading acquirable firms": "; ".join(f"{ent.display_name.get(e, e)} ({v})" for e, v in fz[fz.index.isin(top.index[top.acquirable])].head(3).items())})
lead = pd.DataFrame(lead).set_index("segment").sort_values("families_2020_23", ascending=False); lead.to_csv(OUT / "6_3_segment_leaders.csv")
lead.round(1)

# %% [markdown]
# **Reading.** State Grid leads 10 of 15 segments, but its weight differs a lot: it owns 29% of grid-control families and 35% of pumped hydro (with PowerChina), and much less in batteries. Three segments are **not led by the grid companies, and they are where Enel finds non-Chinese partners**: **flow batteries** (the least Chinese segment, 60%: CAS/Rongke, Sumitomo Electric, ESS Tech), **lithium-ion** (Toyota/PPES, GS Yuasa) and **thermal storage** (Huaneng and Xi'an Jiaotong, then Malta and Siemens among firms). In grid control and power conversion the acquirable leaders are **Sungrow and Huawei**; in compressed air and gravity they are young Chinese firms (§4.1).
#
# ### 6.4 CPC main groups (tutorial view), revised symbols excluded

# %%
mg_clean = mg[~mg.revised_symbol]
pg = S.growth_table(mg_clean.rename(columns={"main_group": "segment"})[["docdb_family_id", "segment"]], fam)
pg = pg[(pg.families_2016_19 >= 30) & (pg.families_2020_23 >= 30)]
pg.to_csv(OUT / "6_4_cpc_main_group_growth.csv"); pg.sort_values("growth_pct", ascending=False).head(12).round(1)

# %% [markdown]
# **Reading.** Without the revised H02J symbols, the fastest-growing main groups are **digital**: G06F 30 (computer-aided design and simulation), G06N 3 (neural networks), G06Q 10 and G06Q 50 (management and utility-specific IT); then energy systems with thermal cycles (F01K) and hydrogen electrolysis (C25B). This confirms the segment view from another angle.
#
# ## 7 · PEST
# Amir's table, kept, with two political factors added in this revision (US foreign-entity rules for storage tax credits; Chinese export controls on battery technology). Every source re-checked on 8 Dec 2026.

# %%
display(Markdown(Path("PEST.md").read_text()))

# %% [markdown]
# ## 8 · Hand-off to Step 3

# %%
links.to_csv(DATA / "entity_links.csv", index=False)                           # contains individuals: internal only
p[["person_id", "psn_name", "entity"]].to_csv(DATA / "applicant_mapping_full.csv", index=False)      # idem (used by Step 3 for self-citations)
ent[ent.index.isin(PUBLIC)].to_csv(OUT / "8_entities_organisations.csv")
ent.to_csv(DATA / "entities.csv")
summary = {
    "families": len(fam), "families_2020_23": int(n_win), "growth_2016_19_to_2020_23_pct": round(sector_growth, 1),
    "entities_2020_23": int(win.entity.nunique()),
    "CR4_2020_23_v1": round(conc.loc[("v1 names", "full"), "CR4_pct"], 2), "CR4_2020_23": round(conc.loc[("final entities", "full"), "CR4_pct"], 2),
    "HHI_2020_23_v1": round(conc.loc[("v1 names", "full"), "HH"], 4), "HHI_2020_23": round(conc.loc[("final entities", "full"), "HH"], 4),
    "CR4_firms_only": round(conc.loc[("final entities, firms only", "full"), "CR4_pct"], 2),
    "top_applicant": top.display_name.iloc[0], "top_applicant_share_pct": round(top.share_of_sector_pct.iloc[0], 1),
    "CN_share_of_families_pct": round(ctry_share.get("CN", np.nan), 1),
    "entrants_family_share_2023_pct": round(entry.loc[2023, "entrants_family_share_pct"], 1),
    "gold_F1_brand_key": round(bench.iloc[2].F1, 3), "gold_F1_without_shared_brands": round(bench.iloc[4].F1, 3),
    "blind_audit_precision_layer3_after_fix": float(aud.loc["layer 3 · sector group", ("pairs still merged with the final rules", "precision (SAME / all)")]),
    "blind_audit_precision_layer2_after_fix": float(aud.loc["layer 2 · brand key", ("pairs still merged with the final rules", "precision (SAME / all)")]),
}
json.dump(summary, open(OUT / "step2_summary.json", "w"), indent=1, default=str); pd.Series(summary)

# %% [markdown]
# ## 9 · Limits
# - Layer 3 covers the largest groups of the sector (with sources); smaller groups rely on the brand key and on rule 2c. Check `outputs/2_2_group_merge_log.csv` before quoting a firm.
# - Ownership is taken as of today (what matters for Enel's partner choices); changes during the window are noted (XJ/Pinggao left State Grid in 2021; ABB Power Grids became Hitachi Energy, 2020–22) and tested in §3.2.
# - The family list comes from the Step-0 classifier (AI-assisted labels, validated on blind samples): counts are estimates of the sector, not a census.
# - Concentration is **inventive** concentration (share of families), not market share. Chinese state-owned groups file many domestic patents; Step 3 weighs inventions by value.
# - 2023 is the last complete priority year in this PATSTAT edition (Step 1 §1.2); 2024–2026 are excluded from every measure.
