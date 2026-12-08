# %% [markdown]
# # Team 12 · Step 3 · Present value of the top firms
# **Utility-scale electricity storage · client Enel · PATSTAT PROD · families with priority year 2020–2023**
#
# Deck Step 3 (kick-off slide): *pick the most interesting companies and create a score for their value at present time using four areas*. We follow Prof. Ascione's tutorial `tutorial_4/40_present_value_score.ipynb` and the textbook (ch. 8, *What is a patent worth?*), which take the four criteria of the Clarivate *Top 100 Global Innovators*:
#
# | Dimension | Question | Main indicator (per firm) | Refinements | Literature |
# |---|---|---|---|---|
# | **Volume** | How much does the firm invent? | firm's families ÷ all sector families in the window | change of share 2016–19 → 2020–23 | Ernst (1998) |
# | **Influence** | Do later inventions build on it? | forward citations from **other** groups (self-citations removed), ÷ mean of the same priority year × CPC subclass, averaged over the firm's families | with self-citations; 2-year window; applicant vs examiner citations; blocking (X/I) citations | Hall, Jaffe & Trajtenberg (2001, 2005) |
# | **Success** | Do examiners grant its patents? | share of national applications granted, each compared with applications of the same office × filing year | raw grant share; EP grant rate | Guellec & van Pottelsberghe (2000) |
# | **Globalization** | Where is it protected? | mean number of offices per family (no WO requests, no kind-T EP translations) | quadrilateral share (CN+EP+JP+US); PCT share | Harhoff, Scherer & Vopel (2003) |
#
# **Why cohort comparisons.** The window **2020–2023** is young: in PATSTAT PROD (citing publications complete to 2025) only part of these families have been cited or decided. A raw count would penalise every 2023 family against a 2020 one. The textbook: *compare applications of the same year, since recent ones are pending*; *divide citations by the average of patents of the same field and year*.
#
# **What is new in this version:** self-citations removed at group level; firms re-identified with the audited Step 2 entities (Toyota Motor and Toyota Industries apart, China Electrical Equipment Group apart from State Grid…); **uncertainty** of every rank (Monte Carlo weights and bootstrap); a ranking computed **within the acquirable firms**; each firm's **technology profile**; a cross-check with 2025 **market shares**.

# %%
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
sys.path[:0] = ["../common", "../step2", "."]
import s3 as S
warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA, OUT = Path("../data_private"), Path("outputs"); OUT.mkdir(exist_ok=True)
WINDOW, PAST = (2020, 2023), (2016, 2019)
LAST_YEAR = 2025                 # last complete year of citing publications in this PATSTAT edition
N_FIRMS, MIN_FAMILIES = 30, 20   # firms scored; minimum portfolio in the window (tutorial 40, 3.2)
NAVY, ORANGE, BLUE, GREEN, GREY, MID, LIGHT = "#002B49", "#EF7B00", "#4F7CA3", "#408C75", "#4A5A6A", "#8A9AAB", "#D9E1E8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 110})
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 48)

apps = pd.read_csv(DATA / "apps.csv.gz", low_memory=False)
fcit = pd.read_csv(DATA / "fcit.csv.gz")
xi = pd.read_csv(DATA / "xi.csv.gz")
cap = pd.read_csv(DATA / "citing_applicants.csv.gz")
step0 = pd.read_csv(DATA / "step0_primary_min.csv.gz", usecols=["docdb_family_id", "cpc_codes"])
links = pd.read_csv(DATA / "entity_links.csv")
ents = pd.read_csv(DATA / "entities.csv", index_col=0)
name_map = pd.read_csv(DATA / "applicant_mapping_full.csv").drop_duplicates("psn_name").set_index("psn_name").entity
seg = pd.read_csv("../step1/outputs/family_segments.csv")

fam_all, nat = S.family_table(apps, step0)
fam_all = fam_all.merge(S.relative_success(fam_all, nat), on="docdb_family_id")
self_pairs = S.self_citations(fcit, links, S.citing_entities(cap, name_map))
fam_all["fwd_all"] = S.forward_citations(fam_all, fcit, LAST_YEAR)                                 # every citing family
fam_all["fwd"] = S.forward_citations(fam_all, fcit, LAST_YEAR, exclude=self_pairs)                  # other groups only (main)
fam_all["fwd_norm"] = S.normalise(fam_all, fam_all.fwd); fam_all["fwd_all_norm"] = S.normalise(fam_all, fam_all.fwd_all)
fam_all["fwd2"] = S.forward_citations(fam_all, fcit, LAST_YEAR, window=2, exclude=self_pairs)       # fixed 2-year window
fam_all["fwd2_norm"] = S.normalise(fam_all, fam_all.fwd2)
fam_all["xi"], fam_all["blocking"] = S.blocking(fam_all, xi)
fam = fam_all[fam_all.priority_year.between(*WINDOW)].copy()
pairs_w = fcit[fcit.cited_family.isin(fam.docdb_family_id)][["citing_family", "cited_family"]].drop_duplicates()
print(f"Sector families {WINDOW[0]}-{WINDOW[1]}: {len(fam):,} · citing-cited pairs to them: {len(pairs_w):,} · "
      f"self-citations (same group on both sides): {100 * np.mean([p in self_pairs for p in zip(pairs_w.citing_family, pairs_w.cited_family)]):.1f}%")

# %% [markdown]
# ## 2 · How young is the window?

# %%
by_year = fam_all[fam_all.priority_year.between(2010, 2024)].groupby("priority_year").agg(
    cited_at_least_once=("fwd_all", lambda s: (s > 0).mean() * 100), mean_citations=("fwd_all", "mean"), share_granted=("success_raw", lambda s: s.mean() * 100))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for a, col, t in [(ax[0], "cited_at_least_once", "Families cited at least once (%)"), (ax[1], "share_granted", "National applications granted so far (%)")]:
    a.axvspan(WINDOW[0] - .5, WINDOW[1] + .5, color=LIGHT, label="scored window"); a.plot(by_year.index, by_year[col], marker="o", color=NAVY); a.set_ylim(0, 100); a.set_title(t); a.set_xlabel("priority year")
ax[0].legend(frameon=False)
from matplotlib.ticker import MaxNLocator
for a in ax: a.xaxis.set_major_locator(MaxNLocator(integer=True))
fig.tight_layout(); fig.savefig(OUT / "2_window_maturity.png", dpi=160); plt.show()
by_year.round(1).T

# %% [markdown]
# Citations and grants fall in the last years because families are **younger**, not worse. Every time-dependent indicator below is divided by the mean of its own cohort (same priority year and CPC subclass for citations; same office and filing year for grants), so a 2023 family is compared only with 2023 families.
#
# ## 3 · Which firms do we score?
# Companies only (tutorial 40, §3), including state-owned groups; universities, public research bodies and individuals are excluded. The 30 largest companies with at least 20 families in the window. **Acquirable** = private or listed; state-owned grid operators and generators (State Grid, CSG, Huaneng…) are Enel's peers, not targets.

# %%
links_w = links[links.docdb_family_id.isin(fam.docdb_family_id)]
company = ents.type.str.startswith("firm") & ~ents.index.str.contains(r"INSTITUTE|UNIVERSITY|ACADEMY|BUREAU|COMMISSION")
n_fam = links_w[links_w.entity.isin(ents.index[company])].groupby("entity").docdb_family_id.nunique().sort_values(ascending=False)
TOP = list(n_fam[n_fam >= MIN_FAMILIES].head(N_FIRMS).index)
firms = ents.loc[TOP, ["country", "type", "state_owned"]].copy()
firms["acquirable"] = ~firms.state_owned
firms["families"] = n_fam.loc[TOP]
lf = links_w[links_w.entity.isin(TOP)]
ACRO = {"CATL", "LG", "DNP", "GS", "ESS", "CHN", "SPIC", "KEPCO", "NARI", "CSG", "ABB", "GE", "BYD", "SK", "TDK", "NEC", "CEEC", "CRRC", "DEC", "CGN", "BMW", "PPES"}
nice = lambda n: " ".join(w if w in ACRO else w.title() for w in n.split()).replace(" Of ", " of ").replace("Corporation", "Corp.")
SHORT = {f: nice(str(ents.loc[f, "display_name"]).split(" (")[0]).replace("Power Construction Corp of China", "PowerChina").replace("State Power Investment Corp", "SPIC").replace("China Energy Investment", "CHN Energy")[:28] for f in TOP}
display(firms.assign(short=pd.Series(SHORT)).reset_index()[["entity", "short", "country", "families", "acquirable"]])

def bars(values, title, xlabel, fmt="{:.2f}", ref=None, ref_label=None):
    v = values.reindex(TOP)[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(v) + 1.2))
    ax.barh([SHORT[f] for f in v.index], v.values, color=[NAVY if firms.acquirable[f] else MID for f in v.index])
    for y, x in enumerate(v.values):
        if pd.notna(x): ax.text(x, y, " " + fmt.format(x), va="center", fontsize=8, color=GREY)
    if ref is not None:
        ax.axvline(ref, color=ORANGE, ls="--", lw=1.2); ax.text(ref, len(v) - 0.4, f" {ref_label}", color=ORANGE, fontsize=8.5)
    ax.set(title=title, xlabel=xlabel); fig.tight_layout(); plt.show(); return fig

# %% [markdown]
# ## 4 · Volume: weight in the sector
# $\text{Volume}_f = \dfrac{\text{families of } f \text{ in 2020–23}}{\text{all sector families in 2020–23}}$ (universities and individuals stay in the denominator). Dark bars: acquirable firms; grey: state-owned.

# %%
volume = (firms.families / len(fam)).rename("volume")
past_links = links[links.docdb_family_id.isin(fam_all.loc[fam_all.priority_year.between(*PAST), "docdb_family_id"])]
past_share = past_links.groupby("entity").docdb_family_id.nunique().reindex(TOP).fillna(0) / fam_all.priority_year.between(*PAST).sum()
volume_change = ((volume - past_share) * 100).rename("volume_change_pp")
bars(volume * 100, "Volume: share of the sector's families, 2020-23", "% of all families", "{:.1f}%").savefig(OUT / "4_volume.png", dpi=160)

# %% [markdown]
# ## 5 · Influence: technological impact on *others*
# Forward citations between DOCDB families (`TLS228`): distinct citing families from the first publication of the cited family to 2025, **excluding citations from families of the same group** (a firm building on its own patents shows continuity, not influence on the field: Hall, Jaffe & Trajtenberg 2005). Each family's count is divided by the mean of its **priority year × main CPC subclass** cohort (cohorts below 20 families fall back to the year): 1 = cited as much as the average family of the same field and year. A firm's influence is the mean over its families.

# %%
influence = S.per_firm(lf, fam, "fwd_norm").reindex(TOP).rename("influence")
bars(influence, "Influence: citations by other groups, relative to same year and CPC subclass", "mean normalised citations (1 = average)", ref=1, ref_label="sector average").savefig(OUT / "5_influence.png", dpi=160)

# %% [markdown]
# **Refinements.** (a) With self-citations, to see who relies on its own citations. (b) A fixed 2-year window (only families whose window is complete). (c) Who cites: citations added by the citing **applicant** (`APP`) signal that a competitor knew the patent; examiner citations (`SEA`, `ISR`, `EXA`…) mark relevant prior art. (d) **Blocking patents**: families cited as X or I (the cited document alone destroys novelty or inventive step), top 10% of their priority year.

# %%
infl_self = S.per_firm(lf, fam, "fwd_all_norm").reindex(TOP).rename("influence_with_self")
self_share = (1 - S.per_firm(lf, fam, "fwd", "sum") / S.per_firm(lf, fam, "fwd_all", "sum")).reindex(TOP).rename("self_citation_share")
infl2 = S.per_firm(lf, fam, "fwd2_norm").reindex(TOP).rename("influence_2y")
xi_w = xi.merge(lf, left_on="cited_family", right_on="docdb_family_id").drop_duplicates(["citing_family", "cited_family", "citn_origin", "entity"])
applicant_share = xi_w.assign(app=xi_w.citn_origin.str.strip().eq("APP")).groupby("entity").app.mean().reindex(TOP).rename("applicant_citation_share")
blocking_share = S.per_firm(lf, fam, "blocking").reindex(TOP).rename("blocking_share")
inf_ref = pd.concat([influence, infl_self, self_share, infl2, applicant_share, blocking_share], axis=1)
print("Spearman with the main influence: with self-citations", round(influence.corr(infl_self, method="spearman"), 2),
      "· 2-year window", round(influence.corr(infl2, method="spearman"), 2))
inf_ref.rename(index=SHORT).sort_values("self_citation_share", ascending=False).round(2)

# %% [markdown]
# **Reading.** 16% of the citations to 2020–23 families come from the same group. Japanese firms and State Grid cite themselves most (Toyota 45%, GS Yuasa 37%, State Grid 34%), Sungrow and the construction groups least (about 10%); removing them hardly changes the order (Spearman 0.98 with the version including them). The leaders on influence are Chinese groups (CEEC, China Electrical Equipment Group, Sungrow, Three Gorges: 1.3–1.6 times their cohort), while Japanese, Korean and European firms sit well below average (Toyota 0.42, Siemens 0.27, Sumitomo Electric 0.20). **Caution:** 80% of the citing families are Chinese and are cited by Chinese examiners (the applicant share of citations is 0–1% for Chinese firms, 10–26% for Toyota, LG, Honda and ESS Tech), so this indicator measures influence *within a China-dominated field*; read it together with globalization.
#
# ## 6 · Success: quality as judged by the examiners
# 80% of the window's families are filed only or first in China, so an EPO-only grant rate (tutorial 6.1) would leave most firms without a value. We use the tutorial's refinement 6.2 (success of the **inventions across offices**) corrected for age: each national application counts as granted (1) or not (0), compared with the grant rate of all applications of the **same office and filing year** in the sector. 1 = granted as often as the average application of its cohort. EP grant rate for firms with at least 10 EP applications.

# %%
success = S.per_firm(lf, fam, "success_rel").reindex(TOP).rename("success")
success_raw = S.per_firm(lf, fam, "success_raw").reindex(TOP).rename("success_raw")
epg = S.per_firm(lf, fam, "ep_granted", "sum").reindex(TOP); epa = S.per_firm(lf, fam, "ep_apps", "sum").reindex(TOP)
ep_rate = (epg / epa).where(epa >= 10).rename("ep_grant_rate")
bars(success, "Success: grants relative to applications of the same office and year", "1 = average of the cohort", ref=1, ref_label="average").savefig(OUT / "6_success.png", dpi=160)
pd.concat([success, success_raw, ep_rate, epa.rename("ep_applications")], axis=1).rename(index=SHORT).round(2)

# %% [markdown]
# **Reading.** Chinese state-owned groups are granted about as often as their cohort (0.9–1.6), Toyota, Honda and Three Gorges above it, while GS Yuasa (0.22), Sumitomo Electric (0.28) and ESS Tech (0.12) are far below: many of their recent EP/US/JP applications are still pending or were refused (EP grant rates 0–2%). Among firms with at least 10 EP applications, Honda (69%), LG (44%) and Huawei (39%) have the best EP grant rates so far.
#
# ## 7 · Globalization: breadth of market protection
# Mean number of distinct offices per family (national/regional applications; PCT requests and kind-T EP translations excluded). Refinements: **quadrilateral** share (filed at CN, EP, JP and US: the Clarivate measure) and PCT share.

# %%
globalization = S.per_firm(lf, fam, "offices").reindex(TOP).rename("globalization")
quad = S.per_firm(lf, fam, "quadrilateral").reindex(TOP).rename("quadrilateral_share")
pct = S.per_firm(lf, fam, "pct").reindex(TOP).rename("pct_share")
bars(globalization, "Globalization: offices per family", "mean number of offices", ref=fam.offices.mean(), ref_label="sector average").savefig(OUT / "7_globalization.png", dpi=160)
pd.concat([globalization, quad, pct], axis=1).rename(index=SHORT).round(2)

# %% [markdown]
# **Reading.** Globalization splits the firms in two: **Chinese state-owned groups protect at home only** (1.00–1.07 offices, no quadrilateral families), while Toyota (3.3 offices, 32% quadrilateral), LG (3.1), ESS Tech (3.0), GS Yuasa (2.9) and Honda (2.7) protect their inventions worldwide; Huawei (2.2) and CATL (2.2, 65% PCT) are the most international Chinese firms, Sungrow much less (1.25).
#
# ## 8 · From four indicators to one score
# **Comparable scales.** Volume is extremely skewed (State Grid alone holds a sixth of the sector, tens of times the median scored firm): with the ratio to the mean it would decide the ranking alone (tutorial 40, §8.3). The main method is **Reciprocal Rank Fusion** (RRF) of the positions; the weighted ratio to the mean is a check.
#
# **Weights for this sector** (tutorial 40, §8.4: *each sector needs its own*):
#
# | Dimension | Weight | Why |
# |---|---|---|
# | Globalization | 0.30 | Enel needs technology it can deploy in Europe and the Americas; protection in many offices is costly, so it reveals the value the owner expects (Harhoff et al. 2003). Step 1 §5: multi-office filing separates valuable from domestic-only inventions in this field |
# | Volume | 0.25 | electrical equipment and batteries are patent-thicket fields where portfolio size matters (Steps 1–2: fast growth, rising concentration) |
# | Influence | 0.25 | technological impact, but citations of 2020–23 families are still accumulating: less than in the coffee-capsule example (0.40) |
# | Success | 0.20 | grants are still pending for many recent filings; the cohort correction makes it fair but noisy |
#
# Section 9 tests how much the ranking depends on these weights.

# %%
WEIGHTS = {"globalization": 0.30, "volume": 0.25, "influence": 0.25, "success": 0.20}
table = pd.concat([volume, influence, success, globalization], axis=1)
relative = table / table.mean()
fig, ax = plt.subplots(figsize=(8, 0.32 * len(TOP) + 1.6))
im = ax.imshow(relative[S.INDICATORS].values, cmap="RdBu", vmin=0, vmax=2, aspect="auto")
ax.set_xticks(range(4), [k.capitalize() for k in S.INDICATORS]); ax.set_yticks(range(len(TOP)), [SHORT[f] for f in TOP])
for i in range(len(TOP)):
    for j, k in enumerate(S.INDICATORS):
        v = relative.iloc[i][k]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v - 1) > .6 else NAVY)
ax.set_title("Each indicator relative to the average scored firm (1 = average)"); plt.colorbar(im, ax=ax, shrink=.7); fig.tight_layout(); fig.savefig(OUT / "8_indicators_heatmap.png", dpi=160); plt.show()

score = pd.DataFrame({"RRF score": S.combine(table, WEIGHTS, "rrf"), "mean score": S.combine(table, WEIGHTS, "mean")})
score["rank RRF"] = S.rank(score["RRF score"]); score["rank mean"] = S.rank(score["mean score"])
positions = table.rank(ascending=False, method="min").astype(int).add_prefix("pos. ")
result = positions.join(score).join(firms[["country", "families", "acquirable"]]).sort_values("rank RRF")
result.rename(index=SHORT).round(1)

# %%
order = result.index[::-1]
w = pd.Series(WEIGHTS); pos = table.rank(ascending=False, method="min"); c = len(TOP)
contrib = 100 * w * (c + 1) / (c + pos[w.index])
fig, ax = plt.subplots(figsize=(11, 0.32 * len(TOP) + 1.4)); left = np.zeros(len(order))
for k, col in zip(w.index, [MID, ORANGE, NAVY, BLUE]):
    vals = contrib.loc[order, k].values; ax.barh([SHORT[f] for f in order], vals, left=left, color=col, label=f"{k} ({w[k]:.0%})"); left += vals
for y, (f, x) in enumerate(zip(order, left)): ax.text(x, y, f" {x:.0f}" + ("" if firms.acquirable[f] else "  · state-owned"), va="center", fontsize=8, color=GREY)
ax.set(xlabel="present score (RRF, 100 = first on every indicator)", title="Present score 2020-23: what makes each score"); ax.legend(frameon=False, loc="lower right", fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "8_present_score.png", dpi=160); plt.show()

# %% [markdown]
# **Reading.** With balanced weights, the four indicators reward different firms, so **no firm leads everywhere**: Three Gorges (strong on volume, influence and success), Toyota (first on globalization), Huaneng, CEEC and Huawei (first on influence) form the top 5. The ratio to the mean puts State Grid first only because of its volume (17% of the sector): this is why RRF is the main method.
#
# ## 9 · How sure are we of each rank?
# ### 9.1 Other weights, other methods, other indicators (tutorial 40 §9)
# Spearman correlation with our ranking (1 = same order; above ~0.8 = the ranking does not depend much on the assumption).

# %%
SCHEMES = {"equal weights": {k: 1 for k in S.INDICATORS}, "size first": {"volume": .4, "globalization": .2, "influence": .2, "success": .2},
           "impact first": {"influence": .4, "globalization": .25, "success": .2, "volume": .15}}
for k in S.INDICATORS:
    SCHEMES[f"without {k}"] = {j: WEIGHTS[j] for j in S.INDICATORS if j != k}
ranks = pd.DataFrame({name: S.rank(S.combine(table, wt, "rrf")) for name, wt in SCHEMES.items()})
ranks["ratio to the mean (our weights)"] = score["rank mean"]
ext = table.join([infl_self, infl2, blocking_share, quad])
variants = {"influence with self-citations": {"influence_with_self": .25, "volume": .25, "success": .2, "globalization": .3},
            "influence 2-year window": {"influence_2y": .25, "volume": .25, "success": .2, "globalization": .3},
            "quadrilateral instead of offices": {"quadrilateral_share": .3, "volume": .25, "influence": .25, "success": .2},
            "plus blocking patents": {"globalization": .25, "volume": .2, "influence": .2, "success": .15, "blocking_share": .2}}
for name, wt in variants.items():
    ranks[name] = S.rank(S.combine(ext.fillna(ext.median()), wt, "rrf"))
rho = ranks.corrwith(score["rank RRF"], method="spearman").rename("Spearman with our ranking")
rho.to_csv(OUT / "9_1_robustness_spearman.csv"); rho.round(2).to_frame()

# %% [markdown]
# **Reading.** All variants correlate 0.82–0.99 with our ranking: the order does not depend on one choice. Dropping globalization or adding blocking patents moves it most (0.82–0.84), as expected for the dimensions where Chinese and non-Chinese firms differ most.
#
# ### 9.2 Rank intervals: random weights and resampled portfolios
# Two sources of uncertainty, each simulated:
# - **Weights.** 5,000 weight vectors drawn (a) around ours (Dirichlet, concentration 20: each weight varies by about ±0.1) and (b) with no opinion at all (flat Dirichlet: any weighting is equally likely).
# - **Portfolio noise.** 500 bootstrap samples of each firm's 2020–23 families (with replacement), recomputing influence, success and globalization: a firm with few, very different families gets a wide interval.
#
# The table gives the median rank, the 90% interval and the probability of being in the top 5.

# %%
mc_c = S.monte_carlo_weights(table, WEIGHTS, concentration=20, seed=0)
mc_f = S.monte_carlo_weights(table, WEIGHTS, concentration=None, seed=1)
bs = S.bootstrap_ranks(lf, fam, TOP, len(fam), WEIGHTS, {"influence": "fwd_norm", "success": "success_rel", "globalization": "offices"}, B=500, seed=2)
def summ(r, lab):
    return pd.DataFrame({f"{lab}: median": r.median(axis=1), f"{lab}: 90% interval": r.quantile(.05, axis=1).astype(int).astype(str) + "–" + r.quantile(.95, axis=1).astype(int).astype(str),
                         f"{lab}: P(top 5)": (r <= 5).mean(axis=1)})
unc = result[["rank RRF"]].join([summ(mc_c, "weights around ours"), summ(mc_f, "any weights"), summ(bs, "bootstrap")])
unc.to_csv(OUT / "9_2_rank_uncertainty.csv"); unc.rename(index=SHORT).round(2)

# %%
fig, ax = plt.subplots(figsize=(9, 0.32 * len(TOP) + 1.4)); yy = np.arange(len(result))[::-1]
for (lab, r, col, off) in [("weights around ours", mc_c, NAVY, .15), ("bootstrap of families", bs, ORANGE, -.15)]:
    lo, hi, md = r.quantile(.05, axis=1).reindex(result.index), r.quantile(.95, axis=1).reindex(result.index), r.median(axis=1).reindex(result.index)
    ax.hlines(yy + off, lo, hi, color=col, lw=2.2, label=f"90% interval · {lab}"); ax.plot(md, yy + off, "o", color=col, ms=3.5)
ax.plot(result["rank RRF"], yy, "|", color=GREY, ms=10, mew=2, label="our rank")
ax.set_yticks(yy, [SHORT[f] for f in result.index]); ax.invert_xaxis(); ax.set(xlabel="rank (1 = best)", title="How stable is each rank?"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
fig.tight_layout(); fig.savefig(OUT / "9_2_rank_intervals.png", dpi=160); plt.show()

# %% [markdown]
# **Reading.** Three Gorges (rank 1–3 in 90% of the weight draws) and Huaneng (2–6) are solid. **Toyota's rank depends on how much weight globalization gets** (1–10 around our weights; median 5 with any weights). Huawei, CEEC, PowerChina and State Grid move within the top 10–13. Below the top 10, positions are uncertain by 5–15 places: Step 5 should use the score as a continuous axis, not as an exact rank.
#
# ## 10 · Momentum: the same score on 2016–2019
# The same indicators on the previous window (mature citations and grants). This is **not** a robustness test: firms really change between the two periods. It shows who rose and who fell, an input for the future score of Step 4.

# %%
fam_p = fam_all[fam_all.priority_year.between(*PAST)]
lp = links[links.docdb_family_id.isin(fam_p.docdb_family_id) & links.entity.isin(TOP)]
np_ = lp.groupby("entity").docdb_family_id.nunique()
both = [f for f in TOP if np_.get(f, 0) >= 10]
tab_p = pd.DataFrame({"volume": np_ / len(fam_p), "influence": S.per_firm(lp, fam_p, "fwd_norm"),
                      "success": S.per_firm(lp, fam_p, "success_rel"), "globalization": S.per_firm(lp, fam_p, "offices")}).loc[both]
r_p = S.rank(S.combine(tab_p, WEIGHTS, "rrf")); r_now = S.rank(S.combine(table.loc[both], WEIGHTS, "rrf"))
mom = pd.DataFrame({"rank 2020-23": r_now, "rank 2016-19": r_p, "families 2016-19": np_.reindex(both), "families 2020-23": firms.families.reindex(both)})
mom["rank change (+ = rose)"] = mom["rank 2016-19"] - mom["rank 2020-23"]
mom.to_csv(OUT / "10_momentum.csv")
print(f"Firms with ≥10 families in both windows: {len(both)} of {len(TOP)}; Spearman 2016-19 vs 2020-23: {r_p.corr(r_now, method='spearman'):.2f}")
mom.rename(index=SHORT).sort_values("rank 2020-23")

# %% [markdown]
# **Reading.** The 2016–19 and 2020–23 rankings are **unrelated** (Spearman −0.05): the landscape was reshuffled. Chinese state-owned groups rose (PowerChina +16 places, Huaneng +12, China Salt Jintan +11) together with Toyota (+14, with PPES), while the incumbents of 2016–19 fell: **Sumitomo Electric and ESS Tech (−17), Panasonic (−16), Hitachi (−12), Honda (−8)**. For Step 4: the Japanese battery and flow-battery leaders are losing ground; Toyota and the Chinese groups are gaining it.
#
# ## 11 · What does each firm invent? Technology profile
# Revealed technological advantage (RTA) by segment (Step 1 §3.4, validated rules): share of the firm's 2020–23 families in a segment ÷ share of all sector families in that segment. RTA > 1 = the firm specialises in it.

# %%
R = S.rta(links, seg, TOP, set(fam.docdb_family_id))
segs = [s for s in R.columns if R[s].notna().any()]
order_seg = seg[seg.docdb_family_id.isin(fam.docdb_family_id)].segment.value_counts().index
R = R[[s for s in order_seg if s in segs]]
R.to_csv(OUT / "11_technology_profile_rta.csv")
fig, ax = plt.subplots(figsize=(12, 0.32 * len(TOP) + 2.2))
im = ax.imshow(np.log2(R.reindex(result.index).clip(lower=1 / 8).fillna(1 / 8)), cmap="PuOr_r", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(len(R.columns)), R.columns, rotation=40, ha="right", fontsize=8); ax.set_yticks(range(len(result)), [SHORT[f] for f in result.index], fontsize=8)
for i, f in enumerate(result.index):
    for j, s_ in enumerate(R.columns):
        v = R.loc[f, s_]
        if pd.notna(v) and v >= 2: ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white")
ax.set_title("Technology profile: RTA by segment (orange = specialised; number shown when RTA ≥ 2)"); fig.colorbar(im, ax=ax, shrink=.6, label="log2 RTA")
fig.tight_layout(); fig.savefig(OUT / "11_technology_profile.png", dpi=160); plt.show()

# %% [markdown]
# **Reading.** Every acquirable firm has a clear profile: **Toyota** (with PPES), **GS Yuasa** and **Panasonic** in lithium-ion cells (RTA 7.6, 14.9, 3.5); **Huawei**, **Sungrow** and **LG** in power conversion and battery management (RTA 2.3–5.0), i.e. the system level; **CATL** in safety and battery management; **Honda** in EV charging and V2G (8.3); **ESS Tech** and **Sumitomo Electric** in flow batteries (9.4 and 7.1); **China Tianying** in gravity storage (16); **Siemens** in thermal storage and hydrogen; **Hitachi** in pumped hydro and conversion.
#
# ## 12 · Result for Enel
# ### 12.1 Ranking among the acquirable firms
# RRF depends on the set of firms ranked, so the acquirable firms are **re-ranked among themselves** (state-owned groups removed before computing positions). The probabilities come from the same Monte Carlo and bootstrap, restricted to the acquirable set.

# %%
ACQ = [f for f in TOP if firms.acquirable[f]]
tab_a = table.loc[ACQ]
sc_a = S.combine(tab_a, WEIGHTS, "rrf"); rk_a = S.rank(sc_a)
mc_a = S.monte_carlo_weights(tab_a, WEIGHTS, concentration=20, seed=3)
bs_a = S.bootstrap_ranks(lf[lf.entity.isin(ACQ)], fam, ACQ, len(fam), WEIGHTS, {"influence": "fwd_norm", "success": "success_rel", "globalization": "offices"}, B=500, seed=4)
top_seg = R.loc[ACQ].apply(lambda r: " · ".join(r[r >= 1.5].sort_values(ascending=False).head(2).index), axis=1)
acq = pd.DataFrame({"short_name": pd.Series(SHORT).reindex(ACQ), "country": firms.country.reindex(ACQ), "families": firms.families.reindex(ACQ),
                    "score (acquirable set)": sc_a, "rank": rk_a, "P(top 5), weights": (mc_a <= 5).mean(axis=1), "P(top 5), bootstrap": (bs_a <= 5).mean(axis=1),
                    "90% interval, bootstrap": bs_a.quantile(.05, axis=1).astype(int).astype(str) + "–" + bs_a.quantile(.95, axis=1).astype(int).astype(str),
                    "rank in full set": result["rank RRF"].reindex(ACQ), "specialisation (RTA ≥ 1.5)": top_seg}).join(positions).sort_values("rank")
acq.to_csv(OUT / "12_1_present_score_acquirable.csv"); acq.set_index("short_name").round(2)

# %% [markdown]
# **Reading.** Among the acquirable firms, **Toyota** (with its battery JV PPES) is first in every simulation. **Huawei** and **Sungrow** follow (top 5 in 89–100% of the simulations), both strong at the system level (power conversion, BMS) but Chinese, so exposed to the US foreign-entity rules and Chinese technology-export controls (Step 2 PEST). **LG, CATL and Honda** compete for places 4–6 (P(top 5) 0.4–0.8). **Hitachi, China Tianying, ESS Tech, Gree and GS Yuasa** form a second group (ranks 7–11), and **Siemens, Panasonic and Sumitomo Electric** close the list.
#
# ### 12.2 Cross-check with the market: who sells storage systems vs who patents
# Patent value and market position are different things (Step 1 §5: integrators protect software and know-how with secrecy). Shares of global BESS system shipments in 2025 from Benchmark Mineral Intelligence (via Electrek); Wood Mackenzie's integrator ranking puts Tesla, Sungrow and BYD first, with Chinese integrators at 76% of the market.

# %%
market = pd.DataFrame([("BYD", 13, r"^BYD$"), ("Tesla", 10, r"^TESLA$"), ("Sungrow", 9, r"^SUNGROW$"), ("CRRC Zhuzhou", 6, r"^CRRC$"), ("CATL", 6, r"^CATL$"),
                       ("HyperStrong", 6, r"HYPER ?STRONG"), ("Huawei", 5, r"^HUAWEI$"), ("Envision", 5, r"ENVISION"), ("Fluence", 4, r"^FLUENCE"), ("Sunwoda", 4, r"SUNWODA")],
                      columns=["firm", "BESS system shipment share 2025 (%)", "rx"]).set_index("firm")
matched = {k: [e for e in links_w.entity.unique() if pd.Series([e]).str.contains(rx).iloc[0]] for k, rx in market.rx.items()}
market["families 2020-23"] = [links_w[links_w.entity.isin(matched[k])].docdb_family_id.nunique() for k in market.index]
market["share of sector families (%)"] = 100 * market["families 2020-23"] / len(fam)
market["present-score rank (full set, of 30)"] = [result["rank RRF"].get(matched[k][0]) if matched[k] and matched[k][0] in TOP else None for k in market.index]
market = market.drop(columns="rx")
market.to_csv(OUT / "12_2_market_cross_check.csv"); market

# **Reading.** Of the ten largest BESS integrators of 2025 (63% of the market together), only **Sungrow, Huawei and CATL** are also among the top patent holders of the sector. **Tesla (10% of the market) has no family in our 2020–23 set**, and BYD (13%), HyperStrong, Envision and Fluence (4–6% each) have 11–17 families each, less than 0.1% of the sector. This confirms Step 1 §5: the integrators' advantage lies in manufacturing scale, supply chains, software and project know-how, which they protect by secrecy and speed, not by patents. For Enel, the present score identifies **technology owners**; the market leaders that patent little have to be judged on market evidence (Step 6).
#
# %%
final = result.join(pd.concat([volume_change, infl_self, self_share, infl2, applicant_share, blocking_share, ep_rate, quad, pct], axis=1)).join(unc.drop(columns="rank RRF"))
final.insert(0, "short_name", pd.Series(SHORT))
final.to_csv(OUT / "step3_present_score.csv")
json.dump({"scored_firms": len(TOP), "acquirable": len(ACQ), "weights": WEIGHTS, "top5_full": [SHORT[f] for f in result.index[:5]],
           "top5_acquirable": acq.short_name.head(5).tolist(), "spearman_min": round(float(rho.min()), 2),
           "momentum_spearman": round(float(r_p.corr(r_now, method="spearman")), 2)}, open(OUT / "step3_summary.json", "w"), indent=1)

# %% [markdown]
# ## 13 · Limits
# - **Young window.** Citations and grants of 2020–23 families are partial; cohort normalisation makes firms comparable, but values are noisier than for a mature window (§10).
# - **Citations.** Self-citations are removed at group level; examiner citations (Chinese examiners cite heavily) remain and are shown separately (applicant share).
# - **Firms** are the audited Step 2 entities (current ownership); smaller groups rely on name rules.
# - **Perimeter.** Families come from the Step-0 classifier (AI-assisted, validated on blind samples); a firm's volume is an estimate.
# - **Influence** is dominated by Chinese examiner citations (§5): it measures influence within a China-dominated field and favours Chinese groups.
# - The score measures **patent value**, not market value or revenues: §12.2 shows that market leaders such as Tesla, Fluence or HyperStrong patent little in this field. Steps 5–6 must combine both.
