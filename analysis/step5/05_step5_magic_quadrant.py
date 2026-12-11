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
# # Team 12 · Step 5 · Where do they sit? The Magic Quadrant
# **Sector:** utility-scale electricity storage · **Client:** Enel · **Firms:** the ten firms of Steps 3 and 4
#
# **What the course asks.** Kick-off slide, Step 5: Gartner's Magic Quadrant *places vendors on two axes, ability to execute
# (present score) and completeness of vision (future score), splitting them into Leaders, Challengers, Visionaries and Niche
# Players… We replace analyst judgement with patent indicators, in the tradition of patent portfolio matrices (Brockhoff,
# 1992; Ernst, 1998)*; *bubble size = number of families; orange = recommended firm* (the recommended firm is marked in
# Step 6). Tutorial 50 (sections 3 and 8): the vertical axis is the present score, the horizontal one the future score, the
# **lines are the medians of the firms**; the client is **not** on the quadrant; a Visionary is a possible **acquisition
# target** only if it is small or mid-sized, a large Visionary, like a Challenger, is a possible **partner** (`LARGE`).
# Step 6 lecture: Leaders are *usually too big to buy: partner, licence, supply agreement*; Niche players are *specialist
# suppliers, co-development*.
#
# **What we add.** Each firm's position comes with its uncertainty: the present score under 5,000 weightings around ours
# (Step 3), the future score under 1,000 bootstrap draws of the newest families (Step 4), combined into the probability of
# each category; and the quadrant is redrawn with the other present and future scores of Steps 3–4.

# %%
import sys, json
from pathlib import Path
sys.path[:0] = ["../step3"]
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import s3 as S

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
NAVY, ORANGE, BLUE, GREEN, GREY, MID, LIGHT, RED = "#002B49", "#EF7B00", "#4F7CA3", "#408C75", "#4A5A6A", "#8A9AAB", "#D9E1E8", "#B03A2E"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 110})
pd.set_option("display.width", 220)
RNG = np.random.default_rng(5)

present = pd.read_csv("../step3/outputs/step3_present_score.csv").set_index("entity")
future = pd.read_csv("../step4/outputs/step4_future_score.csv", index_col=0)
fboot = pd.read_csv("../step4/outputs/9_future_bootstrap.csv")
frob = pd.read_csv("../step4/outputs/9_robustness_scores.csv", index_col=0)
FIRMS = present.index.tolist()
NAME = present.name.to_dict()
PRESENT_W = {"globalization": 0.30, "volume": 0.25, "influence": 0.25, "success": 0.20}   # Step 3, section 8

# Large groups: a partner, not a target (tutorial 50, LARGE). Market capitalisation or revenue in the tens of billions of
# dollars, or a division of such a group. ESS Tech (a small listed company) and Rongke Power (a privately held firm) are
# the two firms small enough to be bought.
LARGE = {"LG", "PANASONIC", "SIEMENS", "SUMITOMO ELECTRIC", "TOYOTA MOTOR", "HUAWEI", "LOTTE", "SUNGROW"}

Q = pd.DataFrame({"name": pd.Series(NAME), "present": present["present score (RRF)"], "future": future["future score"],
                  "families 2015-22": present["families 2015-19"] + present["families 2020-22"],
                  "large group": [f in LARGE for f in FIRMS], "country": present.country}, index=FIRMS)
XM, YM = Q.future.median(), Q.present.median()

def category(x, y, xm, ym):
    return np.where(y > ym, np.where(x > xm, "Leader", "Challenger"), np.where(x > xm, "Visionary", "Niche player"))

MOVE = {"Leader": "partner: alliance, licence, supply", "Challenger": "partner: market access, licensor",
        "Visionary": "acquisition or minority stake", "Niche player": "specialist supplier, co-development"}
Q["category"] = category(Q.future, Q.present, XM, YM)
Q["possible move (Step 6 lecture)"] = [("partner (too large to buy)" if c == "Visionary" and l else MOVE[c])
                                       for c, l in zip(Q.category, Q["large group"])]
print(f"Median lines: present score {YM:.1f}, future score {XM:.0f}")
Q.sort_values(["category", "future"], ascending=[True, False]).round(1)

# %% [markdown]
# ## 1 · The quadrant

# %%
COL = {"Leader": NAVY, "Challenger": BLUE, "Visionary": GREEN, "Niche player": MID}   # orange is kept for the recommended firm (Step 6)

def draw(q, xm, ym, title, fname=None, ax=None, highlight=None, xlabel="Completeness of vision · future score (Step 4, 100 = average firm)",
         ylabel="Ability to execute · present score (Step 3)", small=False):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(10.5, 7.2))
    padx = (q.future.max() - q.future.min()) * .12; pady = (q.present.max() - q.present.min()) * .14
    ax.set_xlim(q.future.min() - padx, q.future.max() + padx * 1.6); ax.set_ylim(q.present.min() - pady, q.present.max() + pady)
    ax.axvline(xm, color=GREY, lw=.8); ax.axhline(ym, color=GREY, lw=.8)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    for text, xx, yy, ha, va in [("CHALLENGERS", x0, y1, "left", "top"), ("LEADERS", x1, y1, "right", "top"),
                                 ("NICHE PLAYERS", x0, y0, "left", "bottom"), ("VISIONARIES", x1, y0, "right", "bottom")]:
        ax.text(xx, yy, f" {text} ", ha=ha, va=va, fontsize=10 if not small else 8, color=MID, weight="bold")
    cat = category(q.future, q.present, xm, ym)
    for (f, r), c in zip(q.iterrows(), cat):
        is_h = highlight is not None and f == highlight
        ax.scatter(r.future, r.present, s=(r["families 2015-22"] * 9 if not small else r["families 2015-22"] * 4),
                   color=ORANGE if is_h else COL[c], alpha=.85 if is_h else .55, edgecolor="white", lw=1, zorder=3)
        label = r["name"] if small else r["name"] + ("" if f not in LARGE else "")
        ax.annotate(label, (r.future, r.present), xytext=(8, 6), textcoords="offset points",
                    fontsize=8 if small else 9.5, color=ORANGE if is_h else NAVY, weight="bold" if is_h else "normal")
    ax.set_xlabel(xlabel, fontsize=9 if small else 10); ax.set_ylabel(ylabel, fontsize=9 if small else 10)
    ax.set_title(title, fontsize=10 if small else 12)
    if own:
        ax.text(x0, y0 - (y1 - y0) * .13, "Bubble size: in-perimeter families 2015–2022. Lines: medians of the ten firms.",
                fontsize=8, color=GREY)
        fig.tight_layout()
        if fname:
            fig.savefig(OUT / fname, dpi=170)
        plt.show()

draw(Q, XM, YM, "The Magic Quadrant of utility-scale storage: who is strong today, who is heading somewhere", "1_magic_quadrant.png")

# %% [markdown]
# **Reading.**
# - **Leaders: Sungrow and LG.** Strong portfolios today and newest filings above the average.
# - **Challengers: ESS Tech, Sumitomo Electric, Panasonic.** The strongest portfolios of 2015–2019 (ESS Tech and Sumitomo
#   Electric are first and second in Step 3), but their newest filings are below the average firm: Sumitomo Electric has
#   the lowest future score of all.
# - **Visionaries: Toyota (with PPES), Huawei, Siemens.** Small present portfolios in the perimeter, the strongest newest
#   filings. All three are large groups: partners, not targets (tutorial 50).
# - **Niche players: Rongke Power and Lotte Chemical**, both flow-battery specialists with little new.
#
# Present and future are **not correlated** (ρ −0.03): the quadrant is not one ranking drawn twice. Note how close the
# horizontal line is to four firms (LG 72.0, Toyota 70.7, Siemens 70.6, Huawei 70.2 against a median of 71.3): their side
# of the line needs the uncertainty of §2.

# %% [markdown]
# ## 2 · How sure are the positions?
# **Present score.** Step 3 combined four indicators (globalization 0.30, volume 0.25, influence 0.25, success 0.20) with
# Reciprocal Rank Fusion. Here the same four indicators are recombined with 5,000 weightings drawn around ours (Dirichlet,
# concentration 20, as in Step 3) and with any weights (flat Dirichlet).
# **Future score.** The 1,000 bootstrap draws of Step 4 (each firm's newest families resampled).
# A firm is above a line in a draw if it ranks in the top five on that axis (the median of ten firms). Drawing the two axes
# independently (they come from different data: 2015–19 portfolios, 2020–22 filings) gives the probability of each category.

# %%
ind = present[["volume", "influence", "success", "globalization"]]

def present_draws(n, concentration):
    w = pd.Series(PRESENT_W); w = w / w.sum()
    alpha = np.ones(len(w)) if concentration is None else w.values * concentration
    W = RNG.dirichlet(alpha, n)
    c = len(ind); contrib = (c + 1) / (c + ind[w.index].rank(ascending=False, method="min").values)
    return pd.DataFrame(100 * contrib @ W.T, index=ind.index)          # firms x n RRF scores

def category_probabilities(P_draws, F_draws, n=5000):
    pr = P_draws.rank(ascending=False).values <= 5                     # firms x nP
    fr = (F_draws.T.rank(ascending=False).values <= 5)                 # firms x nF
    i = RNG.integers(0, pr.shape[1], n); j = RNG.integers(0, fr.shape[1], n)
    hp, hf = pr[:, i], fr[:, j]
    out = pd.DataFrame({"Leader": (hp & hf).mean(1), "Challenger": (hp & ~hf).mean(1),
                        "Visionary": (~hp & hf).mean(1), "Niche player": (~hp & ~hf).mean(1)}, index=P_draws.index)
    return out

Fd = fboot[FIRMS]
Pd = present_draws(5000, 20)
prob = category_probabilities(Pd, Fd)
prob_any = category_probabilities(present_draws(5000, None), Fd)
tab = Q[["name", "category"]].join(prob.round(2))
tab["P(own category)"] = [prob.loc[f, c] for f, c in zip(Q.index, Q.category)]
tab["P(own category), any present weights"] = [prob_any.loc[f, c] for f, c in zip(Q.index, Q.category)]
tab["P(top half today)"] = (Pd.rank(ascending=False) <= 5).mean(axis=1).round(2)
tab["P(top half tomorrow)"] = (Fd.T.rank(ascending=False) <= 5).mean(axis=1).round(2)
tab = tab.sort_values("P(own category)", ascending=False)
tab.round(2).to_csv(OUT / "2_category_probabilities.csv")
tab.round(2)

# %%
fig, ax = plt.subplots(figsize=(10.5, 7.2))
lo_p, hi_p = Pd.quantile(.05, axis=1), Pd.quantile(.95, axis=1)
lo_f, hi_f = Fd.quantile(.05), Fd.quantile(.95)
for f, r in Q.iterrows():
    ax.plot([lo_f[f], hi_f[f]], [r.present] * 2, color=COL[r.category], lw=1.4, alpha=.7)
    ax.plot([r.future] * 2, [lo_p[f], hi_p[f]], color=COL[r.category], lw=1.4, alpha=.7)
    ax.scatter(r.future, r.present, s=60, color=COL[r.category], zorder=3)
    ax.annotate(f"{r['name']} ({tab.loc[f, 'P(own category)']:.0%})", (r.future, r.present), xytext=(6, 5),
                textcoords="offset points", fontsize=8.5, color=NAVY)
ax.axvline(XM, color=GREY, lw=.8); ax.axhline(YM, color=GREY, lw=.8)
ax.set(xlabel="future score (Step 4) · 90% bootstrap interval", ylabel="present score (Step 3) · 90% interval over weightings",
       title="Positions with their uncertainty (in brackets: probability of the category shown)")
fig.tight_layout(); fig.savefig(OUT / "2_quadrant_uncertainty.png", dpi=170); plt.show()

# %% [markdown]
# **Reading.** Five firms are in their category in more than 90% of the draws or close to it: Sumitomo Electric
# (Challenger, 100%), Lotte Chemical and Rongke Power (Niche, 98% and 94%), **Toyota (Visionary, 89%;** in the other 11% a
# Leader: its future score is in the top half in every draw) and Sungrow (Leader, 81%). Huawei, Panasonic and ESS Tech are
# in their category three times out of four (ESS Tech is otherwise a Leader: its future score is close to the vertical
# line). Two positions are genuinely open: **LG** (Leader 49%, Visionary 42%: its present score sits on the line) and
# **Siemens** (Visionary 57%). With any weights for the present score the probabilities fall by 0.05–0.2 but the order stays.

# %% [markdown]
# ## 3 · Does the picture survive other choices?
# The quadrant is redrawn with the other scores of Steps 3 and 4: the present score combined as a ratio to the mean
# instead of RRF, or with equal weights; the future score from the patent-level model (mean predicted probability) instead
# of the recipe, from the tutorial's year-only target, or from the latest filings (2023–2024). For each firm: how many of
# the variants keep it in the same category.

# %%
ratio = present["ratio-to-mean score"]
equal = S.combine(ind, {k: 1 for k in PRESENT_W}, "rrf")
PV = {"present: RRF, our weights (main)": Q.present, "present: ratio to mean": ratio, "present: equal weights": equal}
FV = {"future: rule-based recipe (main)": Q.future,
      "future: model, mean probability": frob["prediction-based (model, chosen aggregation)"],
      "future: model with the tutorial's target": frob["target: year-only cohort (tutorial)"],
      "future: latest filings 2023-24": frob["years: latest 2023–2024"]}
var = {}
for pn, p in PV.items():
    for fn, fv in FV.items():
        var[f"{pn} × {fn}"] = pd.Series(category(fv.reindex(FIRMS), p.reindex(FIRMS), fv.reindex(FIRMS).median(), p.reindex(FIRMS).median()), index=FIRMS)
V = pd.DataFrame(var)
stab = pd.DataFrame({"name": Q.name, "main category": Q.category,
                     "same category in the 12 variants": (V.eq(Q.category, axis=0)).sum(axis=1),
                     "other categories seen": V.apply(lambda r: ", ".join(sorted(set(r) - {Q.category[r.name]})) or "—", axis=1)})
stab = stab.sort_values("same category in the 12 variants", ascending=False)
stab.to_csv(OUT / "3_category_stability.csv")
stab

# %% [markdown]
# **Reading.** Six firms keep their category in all twelve combinations of present and future scores: ESS Tech and
# Sumitomo Electric (Challengers), Toyota and Huawei (Visionaries), LG (Leader) and Lotte Chemical (Niche). Rongke Power
# and Panasonic keep it in 9 of 12. Sungrow and Siemens, which sit near the crossing of the lines, move between categories:
# their label should be read as "near the centre".

# %%
fig, axs = plt.subplots(1, 3, figsize=(17, 5.4))
Qm = Q.copy(); Qm["future"] = frob["prediction-based (model, chosen aggregation)"].reindex(FIRMS) * 100
draw(Qm, Qm.future.median(), YM, "Future from the patent-level model", ax=axs[0], small=True,
     xlabel="mean predicted probability, newest families (%)")
Qe = Q.copy(); Qe["present"] = equal.reindex(FIRMS)
draw(Qe, XM, Qe.present.median(), "Present with equal weights", ax=axs[1], small=True, ylabel="present score, equal weights")
Ql = Q.copy(); Ql["future"] = frob["years: latest 2023–2024"].reindex(FIRMS) * 100
draw(Ql, Ql.future.median(), YM, "Future from the latest filings (2023–24)", ax=axs[2], small=True,
     xlabel="mean predicted probability, 2023–24 families (%)")
fig.tight_layout(); fig.savefig(OUT / "3_quadrant_variants.png", dpi=160); plt.show()

# %% [markdown]
# ## 4 · Today and tomorrow
# The quadrant compresses two rankings. Read separately, they show who is losing momentum and who is gaining it.

# %%
rk = pd.DataFrame({"today (present rank)": Q.present.rank(ascending=False), "tomorrow (future rank)": Q.future.rank(ascending=False)})
fig, ax = plt.subplots(figsize=(7.5, 6))
for f, r in rk.iterrows():
    up = r.iloc[1] < r.iloc[0]
    ax.plot([0, 1], [r.iloc[0], r.iloc[1]], color=ORANGE if up else MID, lw=2 if up else 1.2, marker="o")
    ax.text(-.04, r.iloc[0], f"{NAME[f]} {int(r.iloc[0])}", ha="right", va="center", fontsize=9)
    ax.text(1.04, r.iloc[1], f"{int(r.iloc[1])} {NAME[f]}", ha="left", va="center", fontsize=9, color=ORANGE if up else NAVY)
ax.set_xlim(-.6, 1.6); ax.invert_yaxis(); ax.axis("off")
ax.set_title("Today (Step 3) → tomorrow (Step 4): orange = gaining", loc="left")
fig.tight_layout(); fig.savefig(OUT / "4_today_tomorrow.png", dpi=160); plt.show()
print("Spearman present vs future:", round(spearmanr(Q.present, Q.future).statistic, 2))

# %% [markdown]
# **Reading.** Momentum has changed hands. The flow-battery specialists that lead the present score (ESS Tech 1st,
# Sumitomo Electric 2nd) fall to 6th and 10th tomorrow; Rongke Power and Lotte Chemical stay at the bottom. The firms
# gaining are those working on **system integration, power conversion, grid control and vehicle batteries used for the
# grid** (Toyota 6th → 1st, Huawei 8th → 2nd, LG 5th → 3rd, Siemens 7th → 5th): the same shift seen in the hot subfields of
# Step 4 and in the segment profiles of Step 6.

# %%
result = Q.join(tab[["P(own category)", "P(own category), any present weights", "P(top half today)", "P(top half tomorrow)"]]) \
          .join(stab[["same category in the 12 variants"]])
result.round(2).to_csv(OUT / "step5_quadrant.csv")
json.dump({"median_present": round(float(YM), 2), "median_future": round(float(XM), 1),
           "categories": {NAME[f]: c for f, c in Q.category.items()},
           "p_own_category": {NAME[f]: round(float(v), 2) for f, v in tab["P(own category)"].items()},
           "spearman_present_future": round(float(spearmanr(Q.present, Q.future).statistic), 2)},
          open(OUT / "step5_summary.json", "w"), indent=1)
result.sort_values("future", ascending=False).round(2)

# %% [markdown]
# ## 5 · What the quadrant tells Enel (hand-off to Step 6)
# 1. **No small Visionary.** The three Visionaries are large groups (Toyota, Huawei, Siemens): the route is an alliance, a
#    co-development or a joint venture, not an acquisition. The only firms small enough to buy are ESS Tech (a Challenger
#    whose newest filings are below the average) and Rongke Power (a Niche player).
# 2. **Strong today ≠ strong tomorrow.** Buying the present leaders of flow batteries would buy the past of the sector;
#    the newest filings point to integrated systems, power conversion and the use of vehicle batteries on the grid.
# 3. **The most robust signal** is Toyota: first in the future score under every variant of Step 4, a Visionary in 89%
#    of the draws and in all twelve combinations of scores.
#
# Step 6 starts from Enel's gaps, not from this ranking (Step 6 lecture: *the category follows from the client's gap*), and
# marks the recommended firm in orange on this quadrant.

