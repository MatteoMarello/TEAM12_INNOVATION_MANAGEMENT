# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Team 12 · Step 4 · Who will be strong tomorrow? The future value score
# **Sector:** utility-scale electricity storage · **Client:** Enel · **Firms:** the 10 firms of the present score (Step 3)
#
# **What the course asks.** Kick-off slide, Step 4: *"This is your own algorithm. Grants and citations do not exist yet for
# recent filings: score the last 1–2 years of published applications with forward-looking signals"*, with possible
# ingredients (originality, generality, novel CPC recombination, early filing in hot subfields, text-based novelty) and
# *"even better: prove it works"*: freeze time at T, score with the data of T only, measure what happened after T, compare
# with the baselines of the literature and beat them. The lecture *Predicting future value* (23 Nov) and tutorial 50
# (`tutorial_5/50_predicting_future_value.ipynb`) give the method: ingredients that exist **at publication** (no leakage),
# a **rule-based** recipe (section 5) and a **supervised** model trained on older cohorts and tested on later ones
# (section 6), then **from patents to firms** (section 7) and the quadrant (section 8, our Step 5).
#
# **What we add to the tutorial** (each point is argued where it is used):
# 1. a target compared within **priority year × office of first filing**, because citation habits differ by office as much as by year (§3);
# 2. backward citations **counted per cited family**, a **12-month publication rule** for which citations exist at publication, X/Y share and age of the prior art (Han et al. 2022) (§2);
# 3. text novelty with **backward IDF** (Kelly et al. 2021) on the whole sector, not on examples only (§2.7);
# 4. hot subfields and new CPC pairs measured on the **whole Step-0 sector since the first filings**, CPC **Y tags excluded** (§2.5–2.6);
# 5. a **firm-level back-test** frozen five times (end of 2014–2018) with only what was public at each date, against three outcomes and five baselines, that chooses the aggregation and the score handed to Step 5 by a rule fixed in advance (§8).
#
# *Timing, precisely:* an ingredient is known **within 12 months of the family's first publication** (the search-report rule of §2); nothing after that, and never a forward citation.

# %%
import sys, json, warnings
from pathlib import Path
sys.path[:0] = ["../common", "../step2", "../step3", "."]
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier
import shap
import s3 as S, s4, segments as SG
warnings.filterwarnings("ignore")

DATA, OUT = Path("../data_private"), Path("outputs")
OUT.mkdir(exist_ok=True)
LAST_YEAR = 2025                      # last complete year of citing publications in this PATSTAT edition (Step 3)
H = 3                                 # target window: citations in the 3 years after the priority year (tutorial 50, 6.3)
TOP_SHARE = 0.20                      # "highly cited" = top 20% of its cohort (tutorial 50)
HISTORY, TRAIN, TEST, NEWEST, LATEST = (1900, 2007), (2008, 2015), (2016, 2019), (2020, 2022), (2023, 2024)
NAVY, ORANGE, BLUE, GREEN, GREY, MID, LIGHT = "#002B49", "#EF7B00", "#4F7CA3", "#408C75", "#4A5A6A", "#8A9AAB", "#D9E1E8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 110})
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
RNG = np.random.default_rng(12)

# %% [markdown]
# ## 1 · Families, roles, firms and client
# **Families.** The utility-scale perimeter of Step 3 (`common/segments.py`), all priority years. The **whole** Step-0
# sector (57,283 families since the 1900s) is the reference set for the "never seen before" ingredients.
#
# **Roles of the priority years** (tutorial 50: *old years as history, middle years to learn from, last years = newest
# filings to score*): history to 2007; **train 2008–2015**; **test 2016–2019**; **newest 2020–2022**, scored, and whose
# 3-year window closed in 2025, so that their actual citations give a last check (tutorial 50, 6.10); **latest 2023–2024**,
# the last published years of the kick-off slide, scored as a robustness check only (their search citations are still
# being loaded, §2.3).

# %%
apps = pd.read_csv(DATA / "apps.csv.gz", low_memory=False)
step0 = pd.read_csv(DATA / "step0_primary_min.csv.gz")
fcit = pd.read_csv(DATA / "fcit.csv.gz")
cap = pd.read_csv(DATA / "citing_applicants.csv.gz")
persons = pd.read_csv(DATA / "persons.csv.gz", low_memory=False)
links = pd.read_csv(DATA / "entity_links.csv")
ents = pd.read_csv(DATA / "entities.csv", index_col=0)
name_map = pd.read_csv(DATA / "applicant_mapping_full.csv").drop_duplicates("psn_name").set_index("psn_name").entity
seg = pd.read_csv("../step1/outputs/family_segments.csv")
dates = s4.first_publication(pd.read_csv(DATA / "s4/dates.csv.gz"))
bwd = pd.read_csv(DATA / "s4/bwd.csv.gz", low_memory=False)
cited = pd.read_csv(DATA / "s4/cited.csv.gz", low_memory=False)
npl = pd.read_csv(DATA / "s4/npl.csv.gz")

txt = step0[["docdb_family_id"]].assign(text=(step0.appln_title.fillna("") + ". " + step0.appln_abstract.fillna("")).str.lower())
PERIM = set(SG.in_perimeter(txt, seg))
fam, nat = S.family_table(apps, step0[["docdb_family_id", "cpc_codes"]])
fam = fam.set_index("docdb_family_id")
a = apps.assign(appln_auth=apps.appln_auth.str.strip())
fam["first_office"] = a[a.appln_id == a.earliest_filing_id].groupby("docdb_family_id").appln_auth.first().reindex(fam.index)
fam["office"] = s4.office_group(fam.first_office)
fam["perimeter"] = fam.index.isin(PERIM)

def role(y):
    for name, (lo, hi) in [("history", HISTORY), ("train", TRAIN), ("test", TEST), ("newest", NEWEST), ("latest", LATEST)]:
        if lo <= y <= hi:
            return name
    return "other"
fam["role"] = fam.priority_year.map(role)

present = pd.read_csv("../step3/outputs/step3_present_score.csv").set_index("entity")
FIRMS = present.index.tolist()
NAME = present.name.to_dict()
print(f"Sector families: {len(fam):,}; in the perimeter: {fam.perimeter.sum():,}")
fam[fam.perimeter].groupby("role").size().reindex(["history", "train", "test", "newest", "latest", "other"]).rename("perimeter families").to_frame().T

# %% [markdown]
# **The client.** Tutorial 50 (2.3) profiles the client's portfolio to see which subfields it already covers. Enel's
# families come from PATSTAT (`tip/03_tip_extract_client.py`: applicants named Enel or Endesa, companies only; ENEL-PC, an
# unrelated Polish firm, excluded). They are used in Step 6; here we only check how many fall in our sector.

# %%
client = pd.read_csv(DATA / "s4/client_families.csv")
client_in_sector = client.docdb_family_id.isin(fam.index)
print(f"Enel group: {len(client)} families since {client.priority_year.min()}; in the Step-0 sector: {client_in_sector.sum()}, "
      f"in the utility-scale perimeter: {client.docdb_family_id.isin(PERIM).sum()}")

# %% [markdown]
# ## 2 · Ingredients that exist when the application is published
# Tutorial 50, section 4: *"each ingredient must be known at the publication of the application (t0 + 18 months)… a model
# fed with later information would look accurate on the past but could not be used on the newest filings, which do not
# have it yet (leakage)"*. The first publication date of each family comes from PATSTAT (TLS201, earliest publication of
# any member).
#
# | block | ingredient | definition (at the first publication) | literature |
# |---|---|---|---|
# | team | `n_inventors`, `n_applicants`, `academic` | largest team of one application filed by then; a university or public research body among the applicants | Han et al. 2022 |
# | family | `family_size_pub`, `pct_pub` | offices where the family is filed by then (WO excluded), a PCT request by then | Harhoff et al. 2003 |
# | prior art | `backward_pat`, `backward_npl` | distinct cited patent families, distinct non-patent documents (closeness to science) | Harhoff et al. 2003; Narin 1997 |
# | | `originality` | 1 − Σ s² over the CPC subclasses of the cited families | Trajtenberg, Henderson & Jaffe 1997 |
# | | `recent_prior_art`, `xy_share`, `search_report` | share of cited patents published in the 5 years before; share of X/Y citations; a search report exists | Han et al. 2022; lecture (X/Y at t0) |
# | recombination | `new_pair`, `new_pair_far` | a pair of CPC main groups never seen before in the sector; across two CPC sections | Fleming 2001; Verhoeven et al. 2016 |
# | breadth | `n_groups`, `n_subclasses` | CPC main groups and subclasses | Lerner 1994 |
# | hot subfields | `hot_growth`, `hot_group`, `young_group` | the family enters a CPC group that grew faster than the sector in the 3 years before (vs the 3 before those), or that is less than 5 years old | course construct (kick-off) |
# | text | `text_novelty` | 1 − similarity to the 5 closest families of the previous 5 years (TF-IDF, backward IDF) | Kelly et al. 2021; Arts, Hou & Gomez 2021 |
#
# Generality is not used: it needs forward citations, which the newest filings do not have (kick-off slide: *"use with
# care on recent filings"*). The size of the applicant's portfolio is not used either: it is in the present score, and the
# lecture asks to keep present and future apart.

# %%
cpc = s4.cpc_long(step0)
X = pd.concat([
    s4.team(fam, dates, persons),
    s4.family_at_publication(fam, dates),
    s4.backward(fam, dates, bwd, cited, npl),
    s4.recombination(fam, cpc)[0],
    s4.breadth(fam, cpc),
    s4.hot_subfields(fam, cpc)[0],
    s4.text_novelty(fam, txt.set_index("docdb_family_id").text)], axis=1)
FEATURES = ["n_inventors", "n_applicants", "academic", "family_size_pub", "pct_pub", "backward_pat", "backward_npl",
            "originality", "recent_prior_art", "xy_share", "search_report", "new_pair", "new_pair_far", "n_groups",
            "n_subclasses", "hot_growth", "hot_group", "young_group", "text_novelty"]
missing = X[FEATURES].isna().mean()
X[FEATURES] = X[FEATURES].fillna(0)            # tutorial 50, 4.4: no cited patent -> originality 0 (and so on)
P = fam[fam.perimeter & fam.role.isin(["train", "test", "newest", "latest"])].join(X)
drift = P.groupby("role")[FEATURES].mean().reindex(["train", "test", "newest", "latest"]).T
drift["missing before filling (%)"] = (missing[FEATURES] * 100).round(0)
drift.round(2).to_csv(OUT / "1_ingredients_by_role.csv")
drift.round(2)

# %% [markdown]
# **Reading.** Which citations exist at publication? In the tutorial's EP sample, those of the search phase (examination
# and opposition are dropped). Our families are mostly Chinese, so we checked *when* each citing publication appears:
# Chinese, PCT and Korean citations sit on publications dated at the first publication (median lag 0 days), US ones on
# grants (median 2.4 years later), EP search reports half a year later. Rule: keep the citations of publications that
# appeared **within 12 months of the first publication**, without EXA and OPP. The same rule is applied to every year,
# so the model sees in training the same kind of information it has for the newest filings. The `search_report` row shows
# the one place where the rule is not enough: for 2023–2024 fewer than half of the families have citations yet (DOCDB
# loads them later), against 0.74–0.85 in test and newest years. This is why the newest filings scored for the quadrant
# are **2020–2022**, and 2023–2024 are only a robustness check.
#
# Other drifts (tutorial 50, 6.4): teams grow (3.2 inventors in the training years, 6.0 in the newest) and families at publication shrink (more Chinese
# filings, fewer PCT requests); the model compares families only within cohorts (§3), and the firm comparison is made
# within the same years, so a drift common to all firms does not change their order.
#
# ## 3 · The target: what does "valuable" mean?
# Tutorial 50, 6.3: *highly cited* = strictly above the 80th percentile of the families of the same priority year, citations
# counted in the 3 years after the priority year (distinct citing families, the family itself excluded). One change:
# **the cohort is the priority year × the office of first filing**. Citation habits differ by office: with the tutorial's
# year-only cohort, the share of highly cited families in our training and test years is far from 20% for most offices
# (table below), and a firm would score well or badly for where it files rather than for what it files. Cohorts with
# fewer than 30 families fall back to the year; the tutorial's target is kept as a robustness check (§9).

# %%
self_pairs = S.self_citations(fcit, links, S.citing_entities(cap, name_map))
fam["fwd3"] = s4.forward_window(fam, fcit, H, LAST_YEAR)
fam["fwd3_ext"] = s4.forward_window(fam, fcit, H, LAST_YEAR, exclude=self_pairs)
fam["fwd5"] = s4.forward_window(fam, fcit, 5, LAST_YEAR)
TGT = fam[fam.perimeter & fam.role.isin(["train", "test", "newest"])].copy()
TGT["y"] = s4.cohort_target(TGT.fwd3, TGT.priority_year, TGT.office, TOP_SHARE)
TGT["y_year"] = s4.top_share_target(TGT.fwd3, TGT.priority_year, TOP_SHARE)[0]
TGT["y_ext"] = s4.cohort_target(TGT.fwd3_ext, TGT.priority_year, TGT.office, TOP_SHARE)
fam = fam.join(TGT[["y", "y_year", "y_ext"]])
tt = TGT[TGT.role.isin(["train", "test"])]
office_check = pd.DataFrame({"families": tt.groupby("office").size(),
                             "highly cited, year-only cohort (tutorial) %": tt.groupby("office").y_year.mean() * 100,
                             "highly cited, year x office cohort (ours) %": tt.groupby("office").y.mean() * 100,
                             "mean citations in 3 years": tt.groupby("office").fwd3.mean()}).round(1)
office_check.to_csv(OUT / "2_target_by_office.csv")
office_check

# %% [markdown]
# **Reading.** With the year-only cohort, US- and CN-first families are highly cited three to six times more often than
# JP-, KR- or Europe-first ones; within year × office cohorts every office is close to the 20% target (below it where many
# families tie at the threshold, as in the tutorial's "strictly above"). Half of our ten firms file first in Japan, Korea
# or Germany: without this correction their future score would mostly measure their office.
#
# ## 4 · The supervised model (tutorial 50, section 6)
# Features at t0 → algorithm → inference at t1. Trained on **2008–2015**, tested on **2016–2019** (families the model has
# never seen, filed later: the situation in which it will be used). Four models of the tutorial: logistic regression,
# support vector machine (calibrated), random forest and gradient-boosted trees (XGBoost). Hyper-parameters are the
# usual defaults, fixed before looking at the test years, so the test is not tuned.
#
# **Baselines to beat** (kick-off slide): each ingredient alone, as the literature uses it (family size at publication,
# originality, backward citations, closeness to science, new CPC pair, text novelty, team size), and chance. The lecture's
# third simple baseline, the number of patents, is a firm-level one: it is in §8.

# %%
def log1p(x):
    return np.log1p(np.clip(x, 0, None))

MODELS = {
    "logistic regression": lambda: make_pipeline(FunctionTransformer(log1p), StandardScaler(), LogisticRegression(max_iter=3000)),
    "SVM (calibrated)": lambda: CalibratedClassifierCV(make_pipeline(FunctionTransformer(log1p), StandardScaler(),
                                                                       SVC(kernel="rbf", C=1.0)), cv=3, method="sigmoid"),
    "random forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=5, n_jobs=2, random_state=0),
    "XGBoost": lambda: XGBClassifier(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                     n_jobs=2, random_state=0, eval_metric="logloss", verbosity=0)}
BASELINES = {"family size at publication": "family_size_pub", "originality": "originality", "backward citations": "backward_pat",
             "closeness to science (NPL)": "backward_npl", "new CPC pair": "new_pair", "text novelty": "text_novelty",
             "team size": "n_inventors"}
D = fam[fam.perimeter].join(X[FEATURES])
tr = D[D.role.eq("train") & D.y.notna()]; te = D[D.role.eq("test") & D.y.notna()]
fitted, rows, test_scores = {}, [], {}
for name, make in MODELS.items():
    m = make().fit(tr[FEATURES], tr.y)
    fitted[name] = m
    test_scores[name] = m.predict_proba(te[FEATURES])[:, 1]
    rows.append({"score": name, "kind": "model", **s4.metrics(te.y, test_scores[name])})
for name, col in BASELINES.items():
    test_scores[name] = te[col].values
    rows.append({"score": name, "kind": "baseline (one ingredient)", **s4.metrics(te.y, te[col])})
test_scores["chance"] = RNG.random(len(te))
rows.append({"score": "chance", "kind": "baseline", **s4.metrics(te.y, test_scores["chance"])})
comparison = pd.DataFrame(rows).set_index("score").sort_values("AP", ascending=False)
comparison.round(3).to_csv(OUT / "3_model_comparison_test_2016_19.csv")
print(f"Train {len(tr):,} families ({tr.y.mean():.1%} highly cited); test {len(te):,} ({te.y.mean():.1%})")
comparison.round(3)

# %% [markdown]
# **Is the gap real?** A bootstrap over the test families (1,000 resamples) gives the interval of the difference in average
# precision between the best model and the best single-ingredient baseline.

# %%
BEST = comparison[comparison.kind.eq("model")].index[0]
BEST_BASE = comparison[comparison.kind.str.startswith("baseline (one")].index[0]
from sklearn.metrics import average_precision_score as AP
yb = te.y.values; diffs = []
for _ in range(1000):
    i = RNG.integers(0, len(yb), len(yb))
    if yb[i].sum() == 0:
        continue
    diffs.append(AP(yb[i], test_scores[BEST][i]) - AP(yb[i], test_scores[BEST_BASE][i]))
lo, hi = np.percentile(diffs, [5, 95])
print(f"Best model: {BEST}; best single ingredient: {BEST_BASE}")
print(f"AP difference {np.mean(diffs):.3f}, 90% interval [{lo:.3f}, {hi:.3f}]; base rate {yb.mean():.3f}")

# %% [markdown]
# **Reading.** All four models beat every single ingredient. The best, the **logistic regression** (AP 0.248, ROC AUC 0.63,
# lift 1.7 in the top 10%), finds highly cited families 1.5 times better than chance (0.17) and 25% better than the best
# ingredient alone (team size, 0.199); the gain is clearly above zero (90% interval 0.034–0.063). Among the literature's
# ingredients, originality, closeness to science and family size at publication help a little; a new CPC pair and text
# novelty alone are at chance level. As the tutorial warns, the absolute level is modest: *predicting future citations from
# what is known at publication is hard*, and the literature reports similar AUCs (0.60–0.70). The simple model beats the
# flexible ones (forest, boosting, SVM) on later years: the relations are roughly monotone and the trees overfit the
# training cohorts.

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
curves = list(dict.fromkeys([BEST, "XGBoost" if BEST != "XGBoost" else "random forest", BEST_BASE, "originality"]))
for name, c in zip(curves, [ORANGE, NAVY, GREEN, BLUE]):
        p, r, _ = precision_recall_curve(te.y, test_scores[name])
        ax[0].plot(r, p, color=c, lw=2 if name == BEST else 1.4, label=f"{name} (AP {comparison.loc[name, 'AP']:.2f})")
ax[0].axhline(te.y.mean(), color=GREY, ls="--", lw=1, label=f"chance ({te.y.mean():.2f})")
ax[0].set(xlabel="recall", ylabel="precision", title="Test 2016–19: the model finds highly cited families better")
ax[0].legend(frameon=False, fontsize=8.5)
c2 = comparison.sort_values("AP")
ax[1].barh(c2.index, c2.AP, color=[ORANGE if k == "model" else (LIGHT if s == "chance" else MID) for s, k in zip(c2.index, c2.kind)])
ax[1].axvline(te.y.mean(), color=GREY, ls="--", lw=1)
ax[1].set(xlabel="average precision on 2016–2019 (higher is better)", title="Models vs the literature's single ingredients")
fig.tight_layout(); fig.savefig(OUT / "3_model_vs_baselines.png", dpi=160); plt.show()

# %% [markdown]
# ### What the model looks at (tutorial 50, 6.7)
# SHAP values of the gradient-boosted model on the test years (Lundberg & Lee 2017): how much each ingredient moves the
# prediction, and in which direction. The logistic regression's standardised coefficients give the same reading in a
# linear form.

# %%
xgb = fitted["XGBoost"]
sv = shap.TreeExplainer(xgb).shap_values(te[FEATURES])
imp = pd.DataFrame({"mean |SHAP|": np.abs(sv).mean(0),
                    "direction (corr. value–SHAP)": [np.corrcoef(te[f], sv[:, i])[0, 1] if te[f].std() > 0 else np.nan
                                                     for i, f in enumerate(FEATURES)],
                    "logit coefficient (standardised)": fitted["logistic regression"][-1].coef_[0]},
                   index=FEATURES).sort_values("mean |SHAP|", ascending=False)
imp.round(3).to_csv(OUT / "4_what_the_model_uses.csv")
fig, ax = plt.subplots(figsize=(8, 5.2))
i2 = imp.sort_values("mean |SHAP|")
ax.barh(i2.index, i2["mean |SHAP|"], color=[ORANGE if d > 0 else BLUE for d in i2["direction (corr. value–SHAP)"].fillna(0)])
ax.set(xlabel="mean |SHAP| on the test years (log-odds)", title="Ingredients that raise (orange) or lower (blue) the odds")
fig.tight_layout(); fig.savefig(OUT / "4_shap.png", dpi=160); plt.show()
imp.round(3)

# %% [markdown]
# **Reading.** What raises the odds that a storage family becomes highly cited: a **larger family at publication** (the
# applicant's own bet on its value: Harhoff et al. 2003), a larger **team**, **closeness to science**, **recent prior art**
# (the family builds on what was just invented: Han et al. 2022) and **breadth** (more CPC groups). Originality and text
# novelty matter in both directions (SHAP has no single sign): very original families are rare and their fate is uncertain,
# as the "novelty paradox" of the literature predicts (Verhoeven et al. 2016; Arts et al. 2021: new ideas are cited later
# and more variably). These are the ingredients behind the firm scores of §7.

# %% [markdown]
# ## 5 · The last check: did the model see 2020–2022 coming?
# Tutorial 50, 6.10: the newest families are scored as if we stood at their publication, and *"their actual citations can
# be used afterwards as a last check of the predictions"*: the 3-year window of a 2022 family closed in 2025. The model is
# retrained on 2008–2019 (all families whose outcome was known in 2022) and asked about 2020–2022.

# %%
full = D[D.role.isin(["train", "test"]) & D.y.notna()]
new = D[D.role.eq("newest")].copy()
final = {name: MODELS[name]().fit(full[FEATURES], full.y) for name in MODELS}
for name in MODELS:
    new[f"p_{name}"] = final[name].predict_proba(new[FEATURES])[:, 1]
new["p_future"] = new[f"p_{BEST}"]
chk = new[new.y.notna()]
last = pd.DataFrame([{"score": n, **s4.metrics(chk.y, chk[f"p_{n}"])} for n in MODELS] +
                    [{"score": b, **s4.metrics(chk.y, chk[c])} for b, c in BASELINES.items()] +
                    [{"score": "chance", **s4.metrics(chk.y, RNG.random(len(chk)))}]).set_index("score").sort_values("AP", ascending=False)
last.round(3).to_csv(OUT / "5_last_check_newest_2020_22.csv")
print(f"Newest families checked: {len(chk):,}; highly cited: {chk.y.mean():.1%}")
last.round(3)

# %% [markdown]
# **Reading.** On the 10,268 newest families, scored only with what was known at their publication, the models keep their
# advantage: average precision 0.24–0.26 against 0.16 for chance and 0.19 for the best single ingredient (originality);
# the top 10% of the forest's predictions holds twice the base rate of highly cited families. The model did see 2020–2022
# coming, family by family, as well as it saw 2016–2019.

# %% [markdown]
# ## 6 · The rule-based recipe for Enel (tutorial 50, section 5)
# The tutorial's other road: choose the indicators that, for **this client**, announce a strong firm tomorrow, make them
# comparable (ratio to the mean of the ten firms) and weight them. Enel builds, owns and operates storage plants on four
# continents; what it needs from a partner or a target is the technology that will define the next generation of grid
# storage, from a firm that is moving and that protects it where Enel operates. On the firm's newest families (2020–2022):
#
# | indicator | definition | weight | why, for Enel |
# |---|---|---|---|
# | growth | the firm's newest families ÷ its families of the 4 years before, relative to the sector (tutorial) | 0.20 | momentum: who is investing now |
# | hot subfields | share of newest families in CPC groups that grew faster than the sector (§2.6) | 0.20 | early in the subfields where the sector is going (course construct) |
# | new recombination | share of newest families with a CPC pair never seen in the sector | 0.15 | new directions (Fleming 2001) |
# | text novelty | mean text novelty | 0.15 | distance from the prior art (Kelly et al. 2021) |
# | originality | mean originality | 0.10 | draws on distant knowledge (Trajtenberg et al. 1997) |
# | science | share citing at least one non-patent document | 0.10 | close to science: new chemistries, long-duration storage |
# | reach | share filed in at least two offices or with a PCT request by publication | 0.10 | protection outside the home market, where Enel operates |
#
# Weights are a choice for the client (tutorial: *argue it*); their influence is measured by Monte Carlo (5,000 draws,
# Dirichlet around ours, and any weights), as in Step 3.

# %%
lp = links[links.docdb_family_id.isin(PERIM)][["docdb_family_id", "entity", "year"]].drop_duplicates(["docdb_family_id", "entity"])
RULE_W = {"growth": .20, "hot subfields": .20, "new recombination": .15, "text novelty": .15, "originality": .10,
          "science": .10, "reach": .10}

def rule_indicators(firms, newest, before, L=None, sector_years=None):
    """Firm indicators on the newest families; growth = newest / before, relative to the sector.
    L: firm-family links with a `year` column (priority year by default; publication year in the back-test of §8);
    sector_years: the same year for every perimeter family."""
    L = lp if L is None else L
    Z = L.merge(X[FEATURES], left_on="docdb_family_id", right_index=True)
    zn = Z[Z.year.between(*newest)]
    g = zn.groupby("entity")
    t = pd.DataFrame({"hot subfields": g.hot_group.mean(), "new recombination": g.new_pair.mean(),
                      "text novelty": g.text_novelty.mean(), "originality": g.originality.mean(),
                      "science": g.backward_npl.apply(lambda s: (s > 0).mean()),
                      "reach": g.apply(lambda d: ((d.family_size_pub >= 2) | (d.pct_pub > 0)).mean())})
    nb = Z[Z.year.between(*before)].groupby("entity").docdb_family_id.nunique()
    nn = g.docdb_family_id.nunique()
    sy = fam.loc[fam.perimeter, "priority_year"] if sector_years is None else sector_years
    sector_ratio = sy.between(*newest).sum() / sy.between(*before).sum()
    t["growth"] = ((nn + 1) / (nb.reindex(nn.index).fillna(0) + 1)) / sector_ratio
    t["families"] = nn
    return t.reindex(firms)

def rule_score(ind, w):
    r = ind[list(w)] / ind[list(w)].mean()
    return (r * pd.Series(w)).sum(axis=1)

RI = rule_indicators(FIRMS, NEWEST, (2016, 2019))
RI["rule-based score"] = rule_score(RI, RULE_W)
mc = []
for conc in [20, None]:
    for _ in range(5000):
        w = RNG.dirichlet(np.array(list(RULE_W.values())) * conc if conc else np.ones(len(RULE_W)))
        mc.append((conc, rule_score(RI, dict(zip(RULE_W, w))).rank(ascending=False)))
for conc, label in [(20, "weights around ours"), (None, "any weights")]:
    rk = pd.concat([r for c, r in mc if c == conc], axis=1)
    RI[f"{label}: rank 90% interval"] = [f"{int(np.percentile(rk.loc[f], 5))}–{int(np.percentile(rk.loc[f], 95))}" for f in RI.index]
    RI[f"{label}: P(top 3)"] = (rk <= 3).mean(axis=1).round(2)
RI.insert(0, "name", RI.index.map(NAME))
RI.sort_values("rule-based score", ascending=False).round(2).to_csv(OUT / "6_rule_based.csv")
RI.sort_values("rule-based score", ascending=False).round(2)

# %% [markdown]
# **What drives each firm's score?** Each indicator is divided by the mean of the ten firms, so an indicator where most
# firms are near zero can give a large number of points to the few that are not. Leave one indicator out (its weight shared
# out proportionally among the others) and recompute: the table shows each firm's score and rank without each indicator.

# %%
LOO = {}
for k in RULE_W:
    w = {j: v for j, v in RULE_W.items() if j != k}
    w = {j: v / sum(w.values()) for j, v in w.items()}
    LOO[f"without {k}"] = rule_score(RI, w)
LOO = pd.DataFrame(LOO)
contrib = (RI[list(RULE_W)] / RI[list(RULE_W)].mean() * pd.Series(RULE_W) * 100).round(1)
loo_tab = pd.concat([RI[["name", "rule-based score"]].assign(**{"rule-based score": RI["rule-based score"] * 100}),
                     contrib.add_prefix("points from "), (LOO * 100).round(1),
                     LOO.rank(ascending=False).astype(int).add_prefix("rank ")], axis=1).sort_values("rule-based score", ascending=False)
loo_tab.round(1).to_csv(OUT / "6_rule_leave_one_out.csv")
loo_tab[["name", "rule-based score"] + [c for c in loo_tab if c.startswith("points from")]].round(1)

# %% [markdown]
# **Reading.** Toyota stays first when any single indicator is removed **except hot subfields**: without it Huawei leads and
# Toyota is second. Hot subfields gives Toyota about 70 of its 173 points, because 31% of its newest families enter CPC
# groups that doubled against the sector while most of the ten firms are near zero. Huawei's lead in that variant rests on
# growth (it drops to 7th without growth). So the recipe's ranking depends on how much Enel values *entering the
# fast-growing subfields*; the model-based score, chosen in §8 by a rule fixed in advance, uses no such weighting and keeps
# Toyota first (§9).

# %% [markdown]
# **Reading.** Toyota (with its battery affiliates) leads the recipe: fast growth in the perimeter (×1.9 against the
# sector), the largest share of newest families in hot CPC groups (31%), high originality and wide protection. Huawei's
# score comes from growth (×4.5: it entered utility-scale storage only after 2019); LG's from new combinations and hot
# subfields, although its activity is shrinking. At the bottom, three present leaders: Sumitomo Electric, Lotte Chemical
# and Rongke Power file little that is new, outside hot subfields, and less than before. With weights around ours the top
# three are stable (Toyota always, Huawei and LG most of the time); with any weights Toyota stays in the top three 97% of the
# times.

# %% [markdown]
# ## 7 · From patents to firms (tutorial 50, section 7)
# Each of the firm's newest in-perimeter families (2020–2022) has a predicted probability of becoming highly cited. The
# tutorial lists the ways to add them up: **mean** (quality of the average family), **sum** (expected number of highly
# cited families: grows with size), **top-decile share** (share of the firm's families in the sector's best 10% of
# predictions), **max** and **mean of the top 3** (its best shots). Which one to use is decided by the back-test (§8), not
# by taste. Intervals come from a bootstrap of each firm's families (1,000 resamples).

# %%
TOPDEC = new.p_future.quantile(0.90)
AGG = s4.aggregate(new, lp, FIRMS, "p_future", TOPDEC)
boot = {f: [] for f in FIRMS}
fam_of = lp[lp.year.between(*NEWEST)].groupby("entity").docdb_family_id.apply(list)
for f in FIRMS:
    v = new.p_future.reindex(fam_of.get(f, [])).dropna().values
    for _ in range(1000):
        boot[f].append(RNG.choice(v, len(v)).mean() if len(v) else np.nan)
B = pd.DataFrame(boot)
ranks = B.rank(axis=1, ascending=False)
AGG["mean: 90% interval"] = [f"{np.percentile(B[f], 5):.3f}–{np.percentile(B[f], 95):.3f}" for f in AGG.index]
AGG["mean: rank 90% interval"] = [f"{int(np.percentile(ranks[f], 5))}–{int(np.percentile(ranks[f], 95))}" for f in AGG.index]
AGG["mean: P(top 3)"] = (ranks <= 3).mean().reindex(AGG.index).round(2)
AGG.insert(0, "name", AGG.index.map(NAME))
AGG.round(3).sort_values("mean", ascending=False)

# %% [markdown]
# **The last check, at firm level.** The newest families' 3-year window closed in 2025, so we can compare each firm's
# predicted mean with the share of its newest families that actually became highly cited. We do it for the ten firms and
# for every company with at least 10 newest in-perimeter families (a larger, less hand-picked set).

# %%
act = lp[lp.year.between(*NEWEST)].merge(new[["p_future", "y"]], left_on="docdb_family_id", right_index=True)
ga = act.groupby("entity").agg(families=("y", "size"), predicted=("p_future", "mean"), actual=("y", "mean"))
AGG["actual highly cited share (2020-22, known in 2025)"] = ga.actual.reindex(AGG.index)
many = ga[(ga.families >= 10) & ga.index.map(lambda e: bool(ents.type.get(e, "").startswith("firm")))]
lc = pd.DataFrame({"firms": [10, len(many)],
                   "Spearman predicted vs actual": [spearmanr(AGG["mean"], AGG["actual highly cited share (2020-22, known in 2025)"]).statistic,
                                                    spearmanr(many.predicted, many.actual).statistic]},
                  index=["the ten firms of the quadrant", "all companies with >= 10 newest families"])
lc.round(2).to_csv(OUT / "7_last_check_firms.csv")
lc.round(2)

# %% [markdown]
# **Reading.** The model's firm ranking anticipated reality: for the ten firms, the predicted mean and the share of newest
# families that did become highly cited by 2025 have a rank correlation of **0.78** (Toyota first on both: 48% of its newest
# families became highly cited; Sumitomo Electric last on both, none). Over 63 companies the correlation is 0.30, positive
# but weaker: small portfolios are noisy (tutorial 50, section 7: *a firm with few families can rank high or low by
# chance*). How to add families up, and whether the model or the recipe is the better future score, is a question for
# the back-test.

# %% [markdown]
# ## 8 · Prove it works: freeze time, then look at what happened
# Kick-off slide: *freeze time at T and compute the score using only data available at T; measure what actually happened
# after T; compare with baselines from the literature; beat the baselines*. One freeze with a handful of firms is too noisy
# to tell scores apart (with 20–25 firms a random score reaches |ρ| ≈ 0.35 one time in ten), so we freeze time **five
# times, at the end of 2014, 2015, 2016, 2017 and 2018**, and average. At each T:
# - **only what was public at T.** A family enters the test at T only if its first publication **and** the 12-month window
#   in which §2 collects its backward citations both closed by 31 December of T; citations are counted only from documents
#   published by T. The check is written for every freeze in `outputs/8_backtest_observability.csv` (and asserted in code);
# - the model (the best one of §4) is trained on the families of 2005 to T−3 that pass this rule, the last whose 3-year
#   outcome was known at T (targets and thresholds computed on those families only);
# - it scores each firm's **newest families at T: those first published in T−2 or T−1**, with the same ingredients; the
#   rule-based recipe is computed on the same families, with growth by publication year (T−2..T−1 vs T−6..T−3);
# - firms: every company with at least 5 in-perimeter newest families at T (state-owned groups included: here we test the
#   method, not the shortlist; universities and research bodies excluded).
#
# *Revision (v1.0).* A previous run selected the newest filings by **priority** year T−2..T−1: some of them were published
# after T, and some backward citations arrived up to a year after T. An external review of our pitch caught it; we
# tightened the rule above and re-ran everything downstream. What remains approximate: the sector reference sets of three
# ingredients (growth of CPC groups, first appearance of a CPC pair, earlier texts) use families with an earlier priority
# year, a few of which may still have been unpublished at that date.
#
# **What happened after T**, three outcomes named on the slide:
# 1. **later quality**: share of the firm's families of T..T+3 that became highly cited (year × office cohorts; at least 5 families);
# 2. **5-year forward citations** of its newest families, relative to their year × office cohort mean;
# 3. **later activity**: its in-perimeter families of T..T+3 ÷ T−4..T−1 (log).
#
# **Baselines** known at T: the number of newest families (the lecture's *rank by patent count*), mean family size at
# publication and mean originality (*early family size or originality alone*), and the firm's past share of highly cited
# families (T−8..T−3): a present-score-like baseline. **Chance** is not one random draw but a permutation test: the 95th
# percentile of the average ρ when the scores are shuffled within each freeze (1,000 times).
#
# **Choice fixed in advance:** among the candidate future scores (the four aggregations of the model and the rule-based
# recipe; baselines are not candidates), the one with the highest average ρ over outcomes 1 and 2 (quality) is handed to
# Step 5. Outcome 3 is reported. *Note:* a first version of this section froze time only at 2016 (23 firms) and let the
# baselines compete; we replaced it because of the noise just described, before computing §9.

# %%
company = ents.type.str.startswith("firm") & ~(ents.index + " " + ents.display_name.fillna("")).str.contains(
    r"INSTITUTE|UNIVERSITY|ACADEMY|BUREAU|COMMISSION|DESIGN")
cnt = lambda a, b: lp[lp.year.between(a, b)].groupby("entity").docdb_family_id.nunique()
DT = fam[fam.perimeter].join(X[FEATURES])
DT["t0"] = dates.groupby("docdb_family_id").t0_date.min().reindex(DT.index)       # first publication of the family
lpP = lp.drop(columns="year").merge(DT.t0.dt.year.dropna().astype(int).rename("year"), left_on="docdb_family_id", right_index=True)
cntP = lambda a, b: lpP[lpP.year.between(a, b)].groupby("entity").docdb_family_id.nunique()   # by publication year
LAG = pd.Timedelta(days=365)                                                       # the 12-month rule of backward()
CANDIDATES = ["model: mean", "model: top-decile share", "model: top-3 mean", "model: sum", "rule-based recipe"]
OUTCOMES = ["1 later quality", "2 five-year citations", "3 later activity"]
freezes, obs = {}, []
for T in range(2014, 2019):
    FREEZE = pd.Timestamp(f"{T}-12-31")
    D_T = DT.copy()
    D_T["fwd3_T"] = s4.forward_window(D_T, fcit, H, T)                            # citing documents published by T
    seen = D_T.t0.notna() & (D_T.t0 + LAG <= FREEZE)                               # published, and 12-month window closed, by T
    trT = D_T[D_T.priority_year.between(2005, T - 3) & D_T.fwd3_T.notna() & seen].copy()
    trT["yT"] = s4.cohort_target(trT.fwd3_T, trT.priority_year, trT.office, TOP_SHARE)
    newT = D_T[seen & (D_T.t0.dt.year >= T - 2)].copy()                            # first published in T-2 or T-1
    newT["pT"] = MODELS[BEST]().fit(trT[FEATURES], trT.yT).predict_proba(newT[FEATURES])[:, 1]
    assert (newT.t0 + LAG).max() <= FREEZE and (trT.t0 + LAG).max() <= FREEZE
    obs.append({"freeze": FREEZE.date(), "families scored": len(newT), "their first publications": f"{newT.t0.min().date()} – {newT.t0.max().date()}",
                "latest date any of their signals is known": (newT.t0 + LAG).max().date(), "training families": len(trT),
                "latest date a training signal is known": (trT.t0 + LAG).max().date(), "citations counted up to": f"{T}-12-31",
                "all known by the freeze": bool((newT.t0 + LAG).max() <= FREEZE and (trT.t0 + LAG).max() <= FREEZE)})
    nT = cntP(T - 2, T - 1)
    firms_T = [f for f in nT[nT >= 5].index if company.get(f, False)]
    aggT = s4.aggregate(newT, lp, firms_T, "pT", newT.pT.quantile(0.90))
    sc = pd.DataFrame({"model: mean": aggT["mean"], "model: top-decile share": aggT.top_decile,
                       "model: top-3 mean": aggT.top3, "model: sum": aggT["sum"],
                       "rule-based recipe": rule_score(rule_indicators(firms_T, (T - 2, T - 1), (T - 6, T - 3), lpP,
                                                                       DT.t0.dt.year[seen | (DT.t0.dt.year < T - 2)]), RULE_W)})
    zT = lp.merge(newT[FEATURES], left_on="docdb_family_id", right_index=True).groupby("entity")
    sc["baseline: patent count"] = nT.reindex(firms_T)
    sc["baseline: family size at publication"] = zT.family_size_pub.mean()
    sc["baseline: originality"] = zT.originality.mean()
    past = D_T[D_T.priority_year.between(T - 8, T - 3) & D_T.fwd3_T.notna() & seen].copy()
    past["yP"] = s4.cohort_target(past.fwd3_T, past.priority_year, past.office, TOP_SHARE)
    sc["baseline: past highly cited share"] = lp.merge(past[["yP"]], left_on="docdb_family_id", right_index=True).groupby("entity").yP.mean()
    later = fam[fam.perimeter & fam.priority_year.between(T, T + 3)].copy()
    later["yL"] = s4.cohort_target(later.fwd3, later.priority_year, later.office, TOP_SHARE)
    ol = lp.merge(later[["yL"]], left_on="docdb_family_id", right_index=True).groupby("entity").yL.agg(["mean", "size"])
    f5 = fam.loc[newT.index].copy()
    f5["rel5"] = f5.fwd5 / f5.groupby(["priority_year", "office"]).fwd5.transform("mean")
    oc = pd.DataFrame(index=firms_T)
    oc["1 later quality"] = ol["mean"].where(ol["size"] >= 5)
    oc["2 five-year citations"] = lp.merge(f5[["rel5"]], left_on="docdb_family_id", right_index=True).groupby("entity").rel5.mean()
    oc["3 later activity"] = np.log((cnt(T, T + 3).reindex(firms_T).fillna(0) + 1) / (cnt(T - 4, T - 1).reindex(firms_T).fillna(0) + 1))
    freezes[T] = (sc.reindex(firms_T), oc, len(trT))

def rho(s, o):
    ok = s.notna() & o.notna()
    return spearmanr(s[ok], o[ok]).statistic if ok.sum() >= 5 else np.nan

rows, null = [], {o: [] for o in OUTCOMES}
for name in freezes[2014][0].columns:
    row = {"score at T": name}
    for o in OUTCOMES:
        per = [rho(freezes[T][0][name], freezes[T][1][o]) for T in freezes]
        row[o] = np.nanmean(per)
        bs = []
        for _ in range(500):
            v = []
            for T in freezes:
                sc_, oc_, _ = freezes[T]
                i = RNG.integers(0, len(sc_), len(sc_))
                v.append(rho(sc_[name].iloc[i].reset_index(drop=True), oc_[o].iloc[i].reset_index(drop=True)))
            bs.append(np.nanmean(v))
        row[o + " · 90% CI"] = f"[{np.nanpercentile(bs, 5):.2f}, {np.nanpercentile(bs, 95):.2f}]"
    rows.append(row)
for o in OUTCOMES:
    for _ in range(1000):
        null[o].append(np.nanmean([rho(pd.Series(RNG.permutation(freezes[T][0]["model: mean"].values), index=freezes[T][0].index),
                                       freezes[T][1][o]) for T in freezes]))
BT = pd.DataFrame(rows).set_index("score at T")
BT["quality outcomes (1, 2): mean rho"] = BT[["1 later quality", "2 five-year citations"]].mean(axis=1)
BT = BT.sort_values("quality outcomes (1, 2): mean rho", ascending=False)
NULL95 = {o: np.percentile(null[o], 95) for o in OUTCOMES}
BT.loc["chance (95th percentile of shuffled scores)", OUTCOMES] = [NULL95[o] for o in OUTCOMES]
BT.round(2).to_csv(OUT / "8_backtest_rolling.csv")
pd.DataFrame(obs).to_csv(OUT / "8_backtest_observability.csv", index=False)
info = pd.DataFrame({"firms": {T: len(v[0]) for T, v in freezes.items()}, "training families": {T: v[2] for T, v in freezes.items()}})
print("Freezes:", info.T.to_dict())
BT[["1 later quality", "1 later quality · 90% CI", "2 five-year citations", "2 five-year citations · 90% CI",
    "3 later activity", "3 later activity · 90% CI", "quality outcomes (1, 2): mean rho"]].round(2)

# %%
CHOSEN = BT.loc[CANDIDATES].sort_values("quality outcomes (1, 2): mean rho", ascending=False).index[0]
fig, ax = plt.subplots(figsize=(10.5, 5.4))
b2 = BT.drop("chance (95th percentile of shuffled scores)").sort_values("quality outcomes (1, 2): mean rho")
y = np.arange(len(b2))
col = [ORANGE if i == CHOSEN else (BLUE if i in CANDIDATES else MID) for i in b2.index]
ax.barh(y - .2, b2["1 later quality"], .4, color=col, label="later quality (T..T+3)")
ax.barh(y + .2, b2["2 five-year citations"], .4, color=col, alpha=.5, label="5-year citations of the newest filings")
for o, ls in [("1 later quality", "--"), ("2 five-year citations", ":")]:
    ax.axvline(NULL95[o], color=GREY, ls=ls, lw=1)
ax.text(max(NULL95.values()), len(b2) - .5, " chance (95th pct)", color=GREY, fontsize=8)
ax.set_yticks(y, b2.index); ax.axvline(0, color=GREY, lw=.8)
ax.set(xlabel="Spearman correlation with what happened after T (average of 5 freezes, 2014–2018)",
       title="Time frozen five times: which score saw the future?")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "8_backtest_rolling.png", dpi=160); plt.show()
print("Chosen future score:", CHOSEN)

# %% [markdown]
# **Reading.** Frozen five times, with 35–58 companies each time and only what was public at each date:
# - the **model's mean** has the highest average correlation of the candidate scores with later quality (ρ 0.22, 90%
#   interval 0.06–0.36) and with the 5-year citations of the newest filings (0.43, 0.33–0.51): both above chance (95th
#   percentile of shuffled scores: 0.15 and 0.10). By the rule fixed in advance it is the future score handed to Step 5;
# - the **rule-based recipe** comes next on later quality (0.17) but is weaker on 5-year citations (0.22): the tightened
#   test penalises it more than the model, and it is no longer the chosen score (it was in the previous run);
# - the **patent count**, the lecture's first baseline, does not predict quality (−0.05 and 0.15; mean 0.05, inside the
#   chance band): size today does not announce quality tomorrow. Family size at publication and originality alone also
#   stay below the model;
# - **one baseline beats us on one outcome**: the firm's own share of highly cited families in T−8..T−3 predicts the 5-year
#   citations of its newest filings better (0.63) than any score built on the newest filings alone, while on later quality
#   it is below the model (0.19 vs 0.22). A firm's track record and the promise of its newest filings carry partly
#   different information: this is why the quadrant keeps two axes (Step 5) rather than replacing one with the other;
# - nobody predicts **later activity** well (all |ρ| ≤ 0.24): who files more afterwards is a matter of size and strategy,
#   the present axis' job (Step 3).
#
# The model and the recipe agree on the ten firms (ρ 0.93, §9): choosing one or the other changes little on the quadrant.

# %% [markdown]
# ## 9 · The future score handed to Step 5, and its robustness
# The chosen score (§8) is computed on each firm's newest families 2020–2022. Robustness (as in Step 3): other models,
# the tutorial's year-only target, the target without self-citations, the rule-based recipe, and the latest published
# years 2023–2024; for each, the Spearman correlation of the firm ranking with ours.

# %%
AGGCOL = {"model: mean": "mean", "model: top-decile share": "top_decile", "model: top-3 mean": "top3", "model: sum": "sum"}

AGG_USED = AGGCOL.get(CHOSEN, "mean")          # model variants use the chosen aggregation (mean if the rule is chosen)

def firm_score(scored, col, firms=FIRMS, years=NEWEST, topdec=None):
    agg = s4.aggregate(scored, lp[lp.year.between(*years)], firms, col, topdec if topdec is not None else scored[col].quantile(.9))
    return agg[AGG_USED]

if CHOSEN in AGGCOL:
    FUTURE = firm_score(new, "p_future")
else:
    FUTURE = RI["rule-based score"]
variants = {}
for name in MODELS:
    variants[f"model: {name}"] = firm_score(new, f"p_{name}")
for lab, ycol in [("target: year-only cohort (tutorial)", "y_year"), ("target: without self-citations", "y_ext")]:
    ff = D[D.role.isin(["train", "test"]) & D[ycol].notna()]
    mm = MODELS[BEST]().fit(ff[FEATURES], ff[ycol])
    variants[lab] = firm_score(new.assign(p_alt=mm.predict_proba(new[FEATURES])[:, 1]), "p_alt")
latest = D[D.role.eq("latest")].copy()
latest["p_latest"] = final[BEST].predict_proba(latest[FEATURES])[:, 1]
variants["years: latest 2023–2024"] = firm_score(latest, "p_latest", years=LATEST)
variants["rule-based recipe"] = RI["rule-based score"]
variants["prediction-based (model, chosen aggregation)"] = firm_score(new, "p_future")
rob = pd.DataFrame(variants)
robust = pd.DataFrame({"Spearman with the chosen score": rob.apply(lambda c: spearmanr(c, FUTURE, nan_policy="omit").statistic),
                       "top 3 under this variant": rob.apply(lambda c: ", ".join(NAME[f] for f in c.nlargest(3).index))})
robust.round(2).to_csv(OUT / "9_robustness.csv")
robust.round(2)

# %% [markdown]
# **Reading.** The firm ranking hardly depends on how the future score is built: the logistic model, the gradient-boosted
# trees, the tutorial's year-only target, the target without self-citations and the latest filings (2023–2024) all agree
# with the chosen model-based score (ρ 0.73–0.96), the rule-based recipe too (0.93), and **Toyota is first under every
# variant**. The only outlier is the SVM (ρ 0.28), the weakest model in §4 and §5.

# %% [markdown]
# **Uncertainty of the chosen score.** Each firm's newest families are resampled (1,000 bootstrap draws; growth, a count,
# is kept fixed) and the score recomputed: the 90% interval of its value and rank, and the probability of a top-3 place.
# The draws are saved for the quadrant (Step 5).

# %%
Zn = lp[lp.year.between(*NEWEST)].merge(X[FEATURES], left_on="docdb_family_id", right_index=True)
Zn = Zn[Zn.entity.isin(FIRMS)]
def rule_from(z, growth):
    g = z.groupby("entity")
    t = pd.DataFrame({"hot subfields": g.hot_group.mean(), "new recombination": g.new_pair.mean(),
                      "text novelty": g.text_novelty.mean(), "originality": g.originality.mean(),
                      "science": g.backward_npl.apply(lambda s: (s > 0).mean()),
                      "reach": g.apply(lambda d: ((d.family_size_pub >= 2) | (d.pct_pub > 0)).mean())}).reindex(FIRMS)
    t["growth"] = growth
    return rule_score(t, RULE_W) * 100
draws = []
groups = {f: Zn[Zn.entity == f] for f in FIRMS}
for _ in range(1000):
    z = pd.concat([d.iloc[RNG.integers(0, len(d), len(d))] for d in groups.values()])
    draws.append(rule_from(z, RI.growth))
RB = pd.DataFrame(draws)
if CHOSEN in AGGCOL:                     # the chosen score is a model aggregation: use the model bootstrap of §7
    RB = B * 100
RB.round(3).to_csv(OUT / "9_future_bootstrap.csv", index=False)
rb_rank = RB.rank(axis=1, ascending=False)

out = pd.DataFrame({"name": pd.Series(NAME), "country": present.country, "role in Step 3": present.role,
                    "newest families 2020-22": AGG.families,
                    "future score": FUTURE * (1 if AGG_USED == "sum" and CHOSEN in AGGCOL else 100),
                    "future: 90% interval (bootstrap)": [f"{np.percentile(RB[f], 5):.0f}–{np.percentile(RB[f], 95):.0f}" for f in FIRMS],
                    "future: rank 90% interval (bootstrap)": [f"{int(np.percentile(rb_rank[f], 5))}–{int(np.percentile(rb_rank[f], 95))}" for f in FIRMS],
                    "future: P(top 3) (bootstrap)": (rb_rank <= 3).mean().reindex(FIRMS).round(2),
                    "future: rank 90% interval (weights around ours)": RI["weights around ours: rank 90% interval"],
                    "rule-based score (100 = average firm)": RI["rule-based score"] * 100,
                    "model: mean probability (%)": AGG["mean"] * 100, "model: top-decile share (%)": AGG.top_decile * 100,
                    "model: actual highly cited share 2020-22 (%)": AGG["actual highly cited share (2020-22, known in 2025)"] * 100,
                    "present score (Step 3)": present["present score (RRF)"]}, index=FIRMS)
out["future rank"] = out["future score"].rank(ascending=False).astype(int)
out = out.sort_values("future score", ascending=False)
out.round(2).to_csv(OUT / "step4_future_score.csv")
rob.to_csv(OUT / "9_robustness_scores.csv")
pd.DataFrame(new[["p_future"]].join(fam[["priority_year"]])).to_csv(DATA / "s4/newest_predictions.csv.gz", compression="gzip")
X[FEATURES].join(fam[["priority_year", "office", "perimeter"]]).to_csv(DATA / "s4/features.csv.gz", compression="gzip")   # private: Step 6
print("Spearman present vs future (10 firms):", round(spearmanr(out["future score"], out["present score (Step 3)"]).statistic, 2))
out.round(2)

# %%
fig, ax = plt.subplots(figsize=(10.5, 4.8))
o2 = out.sort_values("future score")
lohi = np.array([[np.percentile(RB[f], 5), np.percentile(RB[f], 95)] for f in o2.index])
ax.hlines(range(len(o2)), lohi[:, 0], lohi[:, 1], color=MID, lw=3)
ax.scatter(o2["future score"], range(len(o2)), color=ORANGE, zorder=3, s=45)
for i, (f, r) in enumerate(o2.iterrows()):
    ax.text(lohi[i, 1] + (0.5 if CHOSEN in AGGCOL else 3), i, f"{int(r['newest families 2020-22'])} newest families", va="center", fontsize=8, color=GREY)
ax.set_yticks(range(len(o2)), o2.name)
MODEL_SCORE = CHOSEN in AGGCOL
ref = o2["future score"].mean() if MODEL_SCORE else 100
ax.axvline(ref, color=GREY, ls="--", lw=1)
ax.text(ref * 1.01, -.45, "average of the ten firms", color=GREY, fontsize=8)
ax.set(xlabel=("future score: mean probability (%) that a newest family becomes highly cited" if MODEL_SCORE else
               "future score (100 = average firm)") + ", with 90% bootstrap interval",
       title="Future score: where each firm's newest filings (2020–22) are heading")
fig.tight_layout(); fig.savefig(OUT / "9_future_score.png", dpi=160); plt.show()

# %%
summary = {"best_model": BEST, "best_single_ingredient": BEST_BASE,
           "test_AP": {k: round(float(v), 3) for k, v in comparison.AP.items()},
           "test_base_rate": round(float(te.y.mean()), 3), "ap_gain_90ci": [round(float(lo), 3), round(float(hi), 3)],
           "newest_check_AP": {k: round(float(v), 3) for k, v in last.AP.items()},
           "newest_base_rate": round(float(chk.y.mean()), 3),
           "backtest_firms_per_freeze": {int(T): len(v[0]) for T, v in freezes.items()}, "chosen_score": CHOSEN,
           "backtest_chance_95": {o: round(float(v), 2) for o, v in NULL95.items()},
           "backtest_mean_rho": {k: round(float(v), 2) for k, v in BT["quality outcomes (1, 2): mean rho"].dropna().items()},
           "last_check_firms": lc["Spearman predicted vs actual"].round(2).to_dict(),
           "future_score": {NAME[f]: round(float(v), 1) for f, v in out["future score"].items()},
           "spearman_present_future": round(float(spearmanr(out["future score"], out["present score (Step 3)"]).statistic), 2)}
json.dump(summary, open(OUT / "step4_summary.json", "w"), indent=1)
summary

# %% [markdown]
# ## 10 · What Step 4 hands to Step 5
# - **The future score** of the ten firms: the **model's mean**, the average probability, according to the patent-level model
#   (§4), that each newest family (2020–2022) becomes highly cited, chosen by a back-test fixed in advance (§8: five
#   freezes, 35–58 firms each, only data public at each freeze; better than chance and than the patent count).
#   `outputs/step4_future_score.csv`, with the bootstrap draws in `outputs/9_future_bootstrap.csv`. Sector base rate: 16%.
# - **The ranking**: Toyota (with PPES) 28%, LG 22%, Huawei 18%, Siemens 16%, Sungrow 15%, ESS Tech 15%, Lotte Chemical
#   13%, Rongke Power 13%, Panasonic 13%, Sumitomo Electric 11%. Toyota is first in every bootstrap draw (rank interval
#   1–1), under every variant of §9 and under the rule-based recipe (173, §6); LG and Huawei are in the top three in 99%
#   and 94% of the draws.
# - **Present and future are not positively correlated** (ρ −0.19): the firms strong today (ESS Tech, Sumitomo Electric,
#   Sungrow) are not, in general, those whose newest filings look strongest. This is what the quadrant needs (Step 5).
# - **The patent-level model** (logistic regression, 19 ingredients known within a year of first publication) is the
#   validated engine: AP 0.248 vs 0.199 for the best single ingredient on 2016–2019, confirmed on 2020–2022 (0.235–0.255
#   vs 0.16 chance); its firm ranking agrees with what actually happened to the newest families (ρ 0.78 on the ten firms,
#   0.30 on the 63 companies with at least 10 newest families).
#
# **Limits.** Citations measure technological impact, not profits (lecture: *the target is a theoretical decision*); the
# firm-level validation has 35–58 firms per freeze, so its intervals are wide; DOCDB loads Chinese citations with a delay,
# which is why 2023–2024 are only a robustness check; the perimeter rule (Step 3) is a safe filter, not a complete one.

