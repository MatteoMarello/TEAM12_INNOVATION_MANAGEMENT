# %% [markdown]
# # Team 12 · Step 3 · Present value of the firms
# **Utility-scale electricity storage · client Enel · PATSTAT PROD · scoring window: priority years 2015–2019**
#
# **What the course asks.** Kick-off slide, Step 3: *pick the most interesting companies (you select how many, according to the story you think is worth telling)* and *create a score for their value at present time using the four main areas*. The Step 6 lecture (7 Dec) narrows it: from hundreds of applicants (Step 2) to **8–10 scored firms** (Step 3), then the quadrant. Method: Prof. Ascione's tutorial `tutorial_4/40_present_value_score.ipynb`; textbook ch. 8.
#
# | Area | Basic indicator (kick-off slide) | Refinements (tutorial 40) | Key source |
# |---|---|---|---|
# | **Volume** | firm's families ÷ all sector families in the window | change of share inside the window | Ernst (1998) |
# | **Influence** | forward citations **within 5 years**, ÷ mean of the same **CPC subclass × priority year**, averaged over the firm's families | 3- and 7-year windows; without self-citations; applicant vs examiner citations; blocking (X/I) citations | Hall, Jaffe & Trajtenberg (2001, 2005) |
# | **Success** | granted ÷ filed applications, **on filings old enough to have been decided** | success across offices; EP grant rate | Guellec & van Pottelsberghe (2000) |
# | **Globalization** | mean number of distinct jurisdictions per family | quadrilateral families (CN, EP, JP, US); PCT share | Harhoff, Scherer & Vopel (2003) |
#
# **Present** means *what has already happened to the patents* (tutorial 40): citations received, examiners' decisions, countries of protection. So the score is computed on a **mature window**, and the newest filings (2020–2022) are left to the **future score of Step 4** (tutorial 50 scores exactly those). This keeps the two axes of the Magic Quadrant independent.
#
# **What changed from the first version (9 Dec 2026)**
#
# | First version | Problem | Now |
# |---|---|---|
# | window 2020–2023, citations and grants corrected by cohort | the course scores the present on decided filings and 5-year citations; 2020–22 belongs to Step 4, so the quadrant's two axes would have measured the same patents | **2015–2019**: the last five priority years before grants and citations drop (§2) |
# | every family of the Step-0 set | the Step-0 classifier (precision 0.57) keeps some cells, packs and vehicle devices with no grid use, which the team rulebook excludes (rules R02, R10); they inflated a few firms (GS Yuasa, Asahi Kasei, Toyota) | **utility-scale perimeter** validated on two label sets (§1) |
# | 30 companies, state-owned groups included | the Step 6 lecture asks for 8–10; state-owned grid companies are not candidates for Enel | **10 acquirable firms** chosen by a stated rule (§3); State Grid and CSG shown as benchmarks |
# | all citations up to 2025, self-citations removed | the slides' basic indicator is citations within 5 years | **5-year citations** (self-citations kept, as in the tutorial and the OECD), the old choices as refinements |
#
# Kept from the first version: the audited Step 2 entities, the four dimensions and their weights, Reciprocal Rank Fusion, the robustness tests, technology profiles and the market cross-check. The archived version is in `archive_v1_2020_23/`.

# %%
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from IPython.display import display, Markdown
sys.path[:0] = ["../common", "../step2", "."]
import s3 as S, segments as SG
warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA, OUT = Path("../data_private"), Path("outputs"); OUT.mkdir(exist_ok=True)
WINDOW = (2015, 2019)          # scoring window (section 2)
NEWEST = (2020, 2022)          # newest filings, scored in Step 4 (tutorial 50)
LAST_YEAR = 2025               # last year of citing publications in this PATSTAT edition
W5 = 5                         # forward-citation window (kick-off slide, tutorial 40 5.1)
N_LEADERS, N_RISING, MIN_FAMILIES = 6, 4, 5
NAVY, ORANGE, BLUE, GREEN, GREY, MID, LIGHT = "#002B49", "#EF7B00", "#4F7CA3", "#408C75", "#4A5A6A", "#8A9AAB", "#D9E1E8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 110})
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)

apps = pd.read_csv(DATA / "apps.csv.gz", low_memory=False)
fcit = pd.read_csv(DATA / "fcit.csv.gz")
xi = pd.read_csv(DATA / "xi.csv.gz")
cap = pd.read_csv(DATA / "citing_applicants.csv.gz")
step0 = pd.read_csv(DATA / "step0_primary_min.csv.gz")
links = pd.read_csv(DATA / "entity_links.csv")
ents = pd.read_csv(DATA / "entities.csv", index_col=0)
name_map = pd.read_csv(DATA / "applicant_mapping_full.csv").drop_duplicates("psn_name").set_index("psn_name").entity
seg = pd.read_csv("../step1/outputs/family_segments.csv")

# %% [markdown]
# ## 1 · The perimeter: which families are utility-scale storage?
# The Step-0 set (57,283 families) was built for recall: its classifier has precision 0.57 on the blind sample, and most of its false positives are the borderline cases discussed in the team on 4 Dec: battery cells and parts with no proven grid use, home storage, vehicles. The team rulebook (ASTRA V4, 20 Nov) excludes them: *ordinary cells, pack electronics and converters need positive deployment evidence* (R10) and *a device demonstrated only in a transport platform* fails (R02). For firm-level scores this matters, because such families concentrate in a few firms.
#
# **Rule** (`common/segments.py`, `in_perimeter`): a family is in the perimeter if its title/abstract shows a network, generation or stationary context (grid, power station, renewable, frequency regulation, peak shaving, microgrid, …), **or** its technology is stationary by nature (flow batteries, pumped hydro, compressed/liquid air: the rulebook's *proven plant architecture*) or grid control.

# %%
txt = step0[["docdb_family_id"]].assign(text=(step0.appln_title.fillna("") + ". " + step0.appln_abstract.fillna("")).str.lower())
PERIM = SG.in_perimeter(txt, seg)
val = pd.read_csv(DATA / "perimeter_validation_summary.csv", index_col=0)
val.to_csv(OUT / "1_perimeter_validation.csv")
print(f"In the perimeter: {len(PERIM):,} of {len(step0):,} families ({100 * len(PERIM) / len(step0):.0f}%)")
val.T.round(2)

# %% [markdown]
# **Reading.** Two independent checks (`common/validate_perimeter.py`):
# - on the **Step-0 blind sample**, the families the rule removes are three times out of four real classifier errors; on its simple-random part, precision rises from 0.76 to 0.85 while 95% of the true positives are kept. Over the whole blind sample (rich in hard, targeted cases) the rule removes a quarter of the false positives: it is a **safe** filter, not a complete one;
# - on the **team ground truth** (300 families labelled with the ASTRA rulebook), it agrees with the rulebook's Gate U (network, industrial or plant relevance) in 82% of the cases and keeps 96% of the families that pass it.
#
# The score uses in-perimeter families; §8 repeats it on all families.

# %%
fam_all, nat = S.family_table(apps, step0[["docdb_family_id", "cpc_codes"]])
fam_all = fam_all.merge(S.relative_success(fam_all, nat), on="docdb_family_id")
fam_all["in_perimeter"] = fam_all.docdb_family_id.isin(PERIM)
self_pairs = S.self_citations(fcit, links, S.citing_entities(cap, name_map))
for w in [3, 5, 7]:
    fam_all[f"fwd{w}"] = S.forward_citations(fam_all, fcit, LAST_YEAR, window=w)
    fam_all[f"fwd{w}_norm"] = S.normalise(fam_all, fam_all[f"fwd{w}"])
fam_all["fwd5_ext"] = S.forward_citations(fam_all, fcit, LAST_YEAR, window=W5, exclude=self_pairs)
fam_all["fwd5_ext_norm"] = S.normalise(fam_all, fam_all.fwd5_ext)
fam_all["xi"], fam_all["blocking"] = S.blocking(fam_all, xi)

# %% [markdown]
# ## 2 · Which priority years can be scored?
# Tutorial 40, §2.1: *recent applications are not granted yet, and recent families are not cited yet: they would look weak only because they are young*; so the window stops **before the drop**. In our sector two curves tell where the drop starts: the share of national applications granted so far, and the share of families whose 5-year citation window is complete in PATSTAT (citations to 2025).

# %%
nat["priority_year"] = nat.docdb_family_id.map(fam_all.set_index("docdb_family_id").priority_year)
maturity = pd.DataFrame({
    "applications granted so far (%)": nat.assign(g=nat.granted.astype(str).str.strip().eq("Y")).groupby("priority_year").g.mean() * 100,
    "families with a complete 5-year citation window (%)": fam_all.groupby("priority_year").fwd5.apply(lambda s: s.notna().mean() * 100),
    "families": fam_all.groupby("priority_year").size()}).loc[2008:2023]
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.axvspan(WINDOW[0] - .5, WINDOW[1] + .5, color=LIGHT, alpha=.7, label="present score (Step 3)")
ax.axvspan(NEWEST[0] - .5, NEWEST[1] + .5, color="#F3E2B8", alpha=.7, label="newest filings (Step 4)")
ax.plot(maturity.index, maturity.iloc[:, 0], marker="o", color=NAVY, label="applications granted so far")
ax.plot(maturity.index, maturity.iloc[:, 1], marker="s", color=ORANGE, label="5-year citation window complete")
ax.set(ylim=(0, 105), ylabel="%", xlabel="priority year", title="Grants and citations drop after 2019: the present score stops there")
ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "2_window.png", dpi=160); plt.show()
maturity.loc[2012:2023].round(1).T

# %% [markdown]
# **Reading.** The grant share is stable at 56–63% up to 2019 and then falls (53% for 2020, 42% for 2022, 25% for 2023); complete 5-year citation windows cover 99% of families up to 2018, 79% in 2019, 40% in 2020 and none after. The window is **2015–2019**: the last five years before the drop (Clarivate also measures the last five years). As in tutorial 40, a family whose 5-year window is not complete gets a *missing* value, not a low one (it concerns part of 2019 only). The years 2020–2022 are the newest filings of Step 4.
#
# ## 3 · Which firms do we score?
# The quadrant must show the client **whom to buy or partner with**, so it needs both the firms strong today and the firms rising now (tutorial 50: *the firms of the quadrant are the same as in the present score*). The rule, decided before computing any score:
# 1. **candidates**: private or listed companies (acquirable or partnerable); universities, public bodies and individuals are mentioned but not scored (Step 6 lecture); state-owned groups (State Grid, CSG, Huaneng…) are Enel's peers, shown as **benchmarks**;
# 2. **6 present leaders**: the largest in-perimeter portfolios of 2015–2019;
# 3. **4 rising firms**: among the others, the largest in-perimeter portfolios of 2020–2022;
# 4. at least **5 families in 2015–2019**, so that each firm has a present score (tutorial 40, §3.2: a minimum portfolio).

# %%
company = ents.type.str.startswith("firm") & ~(ents.index + " " + ents.display_name.fillna("")).str.contains(
    r"INSTITUTE|UNIVERSITY|ACADEMY|BUREAU|COMMISSION|DESIGN|POWER SUPPLY|ELECTRIC POWER (?:CO|COMPANY|RESEARCH)")
lp_all = links[links.docdb_family_id.isin(PERIM)]
count = lambda a, b: lp_all[lp_all.year.between(a, b)].groupby("entity").docdb_family_id.nunique()
pool = pd.DataFrame({"families 2015-19": count(*WINDOW), "families 2020-22": count(*NEWEST)}).fillna(0).astype(int)
pool = pool[pool.index.isin(ents.index[company])]
pool["state_owned"] = ents.state_owned.reindex(pool.index).astype(bool); pool["country"] = ents.country.reindex(pool.index)
cand = pool[~pool.state_owned & pool["families 2015-19"].ge(MIN_FAMILIES)]
LEADERS = cand.sort_values("families 2015-19", ascending=False).head(N_LEADERS).index.tolist()
RISING = cand.drop(LEADERS).sort_values("families 2020-22", ascending=False).head(N_RISING).index.tolist()
TOP = LEADERS + RISING
BENCH = ["STATE GRID CORPORATION OF CHINA", "CHINA SOUTHERN POWER GRID"]
ACRO = {"CATL", "LG", "ESS", "GE", "ABB", "NEC", "LSIS", "BMW", "CSG", "PPES", "CEEC", "KEPCO"}
NICE = {"LOTTE": "Lotte Chemical", "DALIAN RONGKE POWER": "Rongke Power", "TOYOTA MOTOR": "Toyota (with PPES)", "KOBE": "Kobe Steel",
        "STATE GRID CORPORATION OF CHINA": "State Grid", "CHINA SOUTHERN POWER GRID": "China Southern Power Grid", "STANDARD": "Standard Energy",
        "GENERAL ELECTRIC": "GE", "GREE ELECTRIC APPLIANCES": "Gree"}
nice = lambda e: NICE.get(e, " ".join(w if w in ACRO else w.title() for w in str(ents.display_name.get(e, e)).split(" (")[0].split()))
SHORT = {e: nice(e) for e in pool.index.union(BENCH)}
sel = pool.loc[TOP].assign(role=["present leader"] * len(LEADERS) + ["rising"] * len(RISING), name=[SHORT[e] for e in TOP])
nxt = cand.drop(TOP).assign(total=lambda d: d["families 2015-19"] + d["families 2020-22"]).sort_values("total", ascending=False).head(10)
sel.to_csv(OUT / "3_selected_firms.csv")
display(Markdown("**The 10 scored firms**")); display(sel[["name", "country", "role", "families 2015-19", "families 2020-22"]])
display(Markdown("**Next in line** (used in the 20-firm robustness test, §8)")); nxt.assign(name=[SHORT[e] for e in nxt.index])[["name", "country", "families 2015-19", "families 2020-22"]]

# %% [markdown]
# **Reading.** The ten firms cover the storage technologies Enel can deploy: **flow batteries** (Sumitomo Electric, Lotte Chemical, Rongke Power, the DICP-CAS spin-off, and ESS Tech's iron flow), **lithium-ion systems and cells** (LG, Panasonic, Toyota with its battery JV PPES), **grid and power conversion** (Siemens, Sungrow, Huawei). Huawei has only 5 families in 2015–2019: its present score rests on few patents, and the uncertainty analysis (§8) shows it.
#
# ## 4 · The family tables for the window

# %%
def window_tables(window, firms, perimeter=True, base=fam_all):
    f = base[base.priority_year.between(*window)]
    if perimeter:
        f = f[f.in_perimeter]
    lw = links[links.docdb_family_id.isin(f.docdb_family_id)]
    return f, lw, lw[lw.entity.isin(firms)]

fam, links_w, lf = window_tables(WINDOW, TOP)
n_fam = lf.groupby("entity").docdb_family_id.nunique().reindex(TOP)
print(f"Window {WINDOW[0]}-{WINDOW[1]}, in-perimeter families: {len(fam):,}; held by the 10 firms: {lf.docdb_family_id.nunique():,}")

def bars(values, title, xlabel, fmt="{:.2f}", ref=None, ref_label=None, bench=None):
    v = values.reindex(TOP)[::-1]
    labels = [SHORT[f] + ("  ↑" if f in RISING else "") for f in v.index]
    fig, ax = plt.subplots(figsize=(9, 0.36 * len(v) + 1.3))
    ax.barh(labels, v.values, color=[ORANGE if f in RISING else NAVY for f in v.index])
    for y, x in enumerate(v.values):
        if pd.notna(x): ax.text(x, y, " " + fmt.format(x), va="center", fontsize=8, color=GREY)
    if ref is not None:
        ax.axvline(ref, color=GREY, ls="--", lw=1); ax.text(ref, -0.75, f" {ref_label}", color=GREY, fontsize=8.5, va="center")
    off_scale, on_scale = [], []
    if bench is not None:                       # state-owned benchmarks: dotted lines with one label, or a note when off the scale
        for b, x in bench.dropna().items():
            if x > 2 * np.nanmax(v.values):
                off_scale.append(f"{SHORT[b]} {fmt.format(x)}"); continue
            ax.axvline(x, color=MID, ls=":", lw=1.2); on_scale.append((x, f"{SHORT[b]} {fmt.format(x)}"))
        if on_scale:
            ax.text(min(x for x, _ in on_scale), len(v) - 0.4, " " + " · ".join(t for _, t in on_scale), color=MID, fontsize=7.5)
    ax.set(title=title, xlabel=xlabel + (f"   (off the scale: {', '.join(off_scale)})" if off_scale else ""))
    fig.tight_layout(); plt.show(); return fig

_, _, lb = window_tables(WINDOW, BENCH)

# %% [markdown]
# Navy bars: present leaders; orange (↑): rising firms. Dotted lines: the state-owned benchmarks.
#
# ## 5 · Volume: weight in the sector
# $\text{Volume}_f = \dfrac{\text{in-perimeter families of } f \text{ in 2015–19}}{\text{all in-perimeter families in 2015–19}}$. Refinement (tutorial 40, §4.2): **change of share** inside the window, 2018–19 minus 2015–17, in percentage points.

# %%
volume = (n_fam / len(fam)).rename("volume")
yr = lf.merge(fam[["docdb_family_id", "priority_year"]], on="docdb_family_id").groupby(["priority_year", "entity"]).docdb_family_id.nunique().unstack(fill_value=0)
share_y = yr.div(fam.groupby("priority_year").size(), axis=0).reindex(columns=TOP, fill_value=0)
volume_change = ((share_y.loc[2018:2019].mean() - share_y.loc[2015:2017].mean()) * 100).rename("volume_change_pp")
vol_bench = (lb.groupby("entity").docdb_family_id.nunique() / len(fam))
bars(volume * 100, "Volume: share of the sector's families, 2015-19", "% of in-perimeter families", "{:.2f}%", bench=vol_bench * 100).savefig(OUT / "5_volume.png", dpi=160)
pd.DataFrame({"families": n_fam, "volume %": volume * 100, "change of share (pp)": volume_change}).rename(index=SHORT).round(2)

# %% [markdown]
# **Reading.** The present leaders hold 0.7–1.3% of the sector each: the field is fragmented outside China (State Grid alone holds 13.5%, ten times Sumitomo Electric). Inside the window all six leaders **lost share** (−0.1 to −0.9 points between 2015–17 and 2018–19), while Sungrow and Huawei gained: the shift that Step 4 will measure on the newest filings had already started.
#
# ## 6 · Influence: technological impact
# Forward citations between DOCDB families (`TLS228`), **within 5 years** of the cited family's first publication, divided by the mean of the families of the same **priority year × main CPC subclass** (cohorts below 20 families fall back to the year). 1 = cited as much as the average family of the same field and year. As in the tutorial, a family citing itself is dropped and citations from the same firm stay in; the refinements remove them.

# %%
influence = S.per_firm(lf, fam, "fwd5_norm").reindex(TOP).rename("influence")
infl_b = S.per_firm(lb, fam, "fwd5_norm")
bars(influence, "Influence: 5-year forward citations relative to the same year and CPC subclass", "1 = average family", ref=1, ref_label="sector average", bench=infl_b).savefig(OUT / "6_influence.png", dpi=160)
xi_w = xi.merge(lf, left_on="cited_family", right_on="docdb_family_id").drop_duplicates(["citing_family", "cited_family", "citn_origin", "entity"])
inf_ref = pd.DataFrame({
    "influence (5 years)": influence,
    "3 years": S.per_firm(lf, fam, "fwd3_norm").reindex(TOP),
    "7 years": S.per_firm(lf, fam, "fwd7_norm").reindex(TOP),
    "5 years, other groups only": S.per_firm(lf, fam, "fwd5_ext_norm").reindex(TOP),
    "self-citation share": 1 - S.per_firm(lf, fam, "fwd5_ext", "sum").reindex(TOP) / S.per_firm(lf, fam, "fwd5", "sum").reindex(TOP),
    "applicant-citation share": xi_w.assign(app=xi_w.citn_origin.str.strip().eq("APP")).groupby("entity").app.mean().reindex(TOP),
    "blocking share (X/I, top 10%)": S.per_firm(lf, fam, "blocking").reindex(TOP)})
print("Families with a complete window:", {w: f"{fam[f'fwd{w}'].notna().mean():.0%}" for w in [3, 5, 7]})
print("Spearman with the 5-year ranking:", inf_ref.iloc[:, 1:4].corrwith(influence, method="spearman").round(2).to_dict())
inf_ref.rename(index=SHORT).round(2)

# %% [markdown]
# **Reading.** **ESS Tech** is the most influential (2.1 times its cohort; 1.5 without its own citations), followed by **Sungrow** (1.1) and **Huawei** (1.0), whose families are also the most often **blocking** (cited as X/I against later applications: about 40% of their families). The large Japanese and Korean portfolios are cited less than average (LG 0.53, Lotte 0.51, Sumitomo 0.79); **Siemens** is the firm most cited by competitors themselves (32% applicant citations). The order hardly depends on the window (Spearman 0.94 with 3 years, 0.81 with 7 years) or on self-citations (0.96).
#
# ## 7 · Success and globalization
# **Success.** Granted ÷ filed national applications (filings of 2015–19 have been decided: §2). Offices differ a lot (CNIPA, JPO, KIPO, USPTO, EPO grant at different rates), and these firms file at different offices, so the main indicator compares **each application with the applications of the same office and filing year** in the sector (tutorial 40 §6.2, success across offices): 1 = granted as often as its cohort. The raw share and the EP grant rate (tutorial 6.1, firms with at least 10 EP applications) are shown next to it.
#
# **Globalization.** Mean number of distinct offices per family (national and regional applications; PCT requests and kind-T EP translations excluded). Refinements: quadrilateral share (CN + EP + JP + US, the Clarivate measure) and PCT share. EP validations (`TLS231` legal events) were not extracted.

# %%
success = S.per_firm(lf, fam, "success_rel").reindex(TOP).rename("success")
epg, epa = S.per_firm(lf, fam, "ep_granted", "sum").reindex(TOP), S.per_firm(lf, fam, "ep_apps", "sum").reindex(TOP)
globalization = S.per_firm(lf, fam, "offices").reindex(TOP).rename("globalization")
sg_ref = pd.DataFrame({"success (vs office-year)": success, "share granted": S.per_firm(lf, fam, "success_raw").reindex(TOP),
                       "EP grant rate": (epg / epa).where(epa >= 10), "EP applications": epa,
                       "globalization (offices)": globalization, "quadrilateral share": S.per_firm(lf, fam, "quadrilateral").reindex(TOP),
                       "PCT share": S.per_firm(lf, fam, "pct").reindex(TOP)})
bench_tab = pd.DataFrame({"success (vs office-year)": S.per_firm(lb, fam, "success_rel"), "globalization (offices)": S.per_firm(lb, fam, "offices")})
fig1 = bars(success, "Success: grants relative to applications of the same office and year", "1 = average of the cohort", ref=1, ref_label="average", bench=bench_tab.iloc[:, 0]); fig1.savefig(OUT / "7_success.png", dpi=160)
fig2 = bars(globalization, "Globalization: offices per family, 2015-19", "mean number of offices", ref=fam.offices.mean(), ref_label="sector average", bench=bench_tab.iloc[:, 1]); fig2.savefig(OUT / "7_globalization.png", dpi=160)
sg_ref.rename(index=SHORT).round(2)

# %% [markdown]
# **Reading.** **Sungrow, Rongke and LG** are granted more often than their cohorts (1.2–1.35); **Lotte, Siemens and Sumitomo Electric** less (0.6–0.7). At the EPO, LG (85%), Panasonic (64%) and Sumitomo (54%) are granted often, ESS Tech rarely so far (6% of 18 EP applications). Globalization separates two strategies: **ESS Tech and Sumitomo Electric protect worldwide** (4.3 and 3.7 offices per family, half of the families quadrilateral), Panasonic, Siemens, Toyota and Huawei in 2–2.5 offices, while **Rongke and Sungrow file almost only in China** (1.1–1.2 offices), like State Grid (1.0).
#
# ## 8 · One score per firm
# **Weights** (tutorial 40 §8.4: each sector needs its own):
#
# | Dimension | Weight | Why, for Enel |
# |---|---|---|
# | Globalization | 0.30 | Enel needs technology it can deploy in Europe and the Americas; protection in many offices is costly, so it reveals the value the owner expects (Harhoff et al. 2003); Step 1 §5 shows that multi-office filing separates valuable from domestic-only inventions in this field |
# | Volume | 0.25 | batteries and power electronics are crowded fields, where portfolio size gives freedom to operate and bargaining power |
# | Influence | 0.25 | technological impact; not more, because two thirds of the citations to 2015–19 families come from Chinese filings, mostly added by examiners, so citations partly measure visibility in a China-dominated field |
# | Success | 0.20 | an examination standard that differs across offices: corrected by cohort, still the noisiest of the four |
#
# **Combination.** Ranks combined with **Reciprocal Rank Fusion** (tutorial 40, solution B): $\text{score}_f=\sum_k w_k\,\frac{c+1}{c+\text{rank}_{f,k}}$ with $c$ = number of firms, scaled to 100 = first on every indicator. The weighted ratio to the mean (solution A) is the check.

# %%
WEIGHTS = {"globalization": 0.30, "volume": 0.25, "influence": 0.25, "success": 0.20}
table = pd.concat([volume, influence, success, globalization], axis=1)
score = pd.DataFrame({"present score (RRF)": S.combine(table, WEIGHTS, "rrf"), "ratio-to-mean score": S.combine(table, WEIGHTS, "mean")})
score["rank"] = S.rank(score["present score (RRF)"]); score["rank, ratio to mean"] = S.rank(score["ratio-to-mean score"])
positions = table.rank(ascending=False, method="min").astype(int).add_prefix("position: ")
result = sel[["name", "country", "role", "families 2015-19", "families 2020-22"]].join(table).join(positions).join(score).sort_values("rank")
display(result.set_index("name").drop(columns=["families 2020-22"]).round(3))

order = result.index[::-1]; w = pd.Series(WEIGHTS); c = len(TOP); pos = table.rank(ascending=False, method="min")
contrib = 100 * w * (c + 1) / (c + pos[w.index])
fig, ax = plt.subplots(figsize=(11, 0.4 * len(TOP) + 1.4)); left = np.zeros(len(order))
for k, col in zip(w.index, [BLUE, MID, NAVY, GREEN]):
    vals = contrib.loc[order, k].values; ax.barh([SHORT[f] + ("  ↑" if f in RISING else "") for f in order], vals, left=left, color=col, label=f"{k} ({w[k]:.0%})"); left += vals
for y, x in enumerate(left): ax.text(x, y, f" {x:.0f}", va="center", fontsize=8.5, color=GREY)
ax.set(xlabel="present score (100 = first on every indicator)", title="Present score, 2015-19: what makes each score"); ax.legend(frameon=False, loc="lower right", fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "8_present_score.png", dpi=160); plt.show()

# %% [markdown]
# **Reading.** **ESS Tech** (first on influence and globalization) and **Sumitomo Electric** (first on volume, second on globalization) lead, under both combination methods. **Sungrow** is third with RRF thanks to influence and success, but seventh with the ratio to the mean, which punishes its domestic-only filing more. Positions 4–9 lie within 5 points of each other (70–74.5 out of 100): the middle of the ranking is a group, not an order. **Lotte Chemical** is last: largest portfolio after Sumitomo, but little cited, rarely granted and mostly domestic.
#
# ### 8.1 Benchmarks: the state-owned grid companies
# Same indicators for State Grid and China Southern Power Grid (not ranked: they are Enel's peers, not candidates).

# %%
bench = pd.DataFrame({"families": lb.groupby("entity").docdb_family_id.nunique(), "volume": vol_bench, "influence": infl_b,
                      "success": bench_tab.iloc[:, 0], "globalization": bench_tab.iloc[:, 1],
                      "quadrilateral share": S.per_firm(lb, fam, "quadrilateral")}).reindex(BENCH)
bench.to_csv(OUT / "8_1_benchmarks.csv"); bench.rename(index=SHORT).round(3)

# %% [markdown]
# ## 9 · How robust is the ranking?
# ### 9.1 Other weights, other indicators, other choices (tutorial 40, §9)
# Each line recomputes the ranking of the same ten firms with one choice changed; Spearman with our ranking (1 = same order).

# %%
def rank_of(tab, weights=WEIGHTS, method="rrf"):
    return S.rank(S.combine(tab, weights, method))

def table_for(window=WINDOW, perimeter=True, infl_col="fwd5_norm", firms=TOP):
    f, lw_, lf_ = window_tables(window, firms, perimeter)
    n = lf_.groupby("entity").docdb_family_id.nunique().reindex(firms)
    return pd.DataFrame({"volume": n / len(f), "influence": S.per_firm(lf_, f, infl_col).reindex(firms),
                         "success": S.per_firm(lf_, f, "success_rel").reindex(firms), "globalization": S.per_firm(lf_, f, "offices").reindex(firms)})

R = {}
for name, wt in {"equal weights": dict.fromkeys(S.INDICATORS, 1), "size first": {"volume": .4, "globalization": .2, "influence": .2, "success": .2},
                 "impact first": {"influence": .4, "globalization": .25, "success": .2, "volume": .15}}.items():
    R[name] = rank_of(table, wt)
for k in S.INDICATORS:
    R[f"without {k}"] = rank_of(table, {j: WEIGHTS[j] for j in S.INDICATORS if j != k})
R["ratio to the mean"] = score["rank, ratio to mean"]
R["influence: 3-year window"] = rank_of(table.assign(influence=inf_ref["3 years"]))
R["influence: 7-year window"] = rank_of(table.assign(influence=inf_ref["7 years"]))
R["influence: without self-citations"] = rank_of(table.assign(influence=inf_ref["5 years, other groups only"]))
R["globalization: quadrilateral share"] = rank_of(table.assign(globalization=sg_ref["quadrilateral share"]))
R["success: raw share granted"] = rank_of(table.assign(success=sg_ref["share granted"]))
R["all Step-0 families (no perimeter)"] = rank_of(table_for(perimeter=False))
R["window 2014-2018 (all 5-year windows complete)"] = rank_of(table_for(window=(2014, 2018)))
R["window 2012-2019"] = rank_of(table_for(window=(2012, 2019)))
LEAD20 = cand.sort_values("families 2015-19", ascending=False).head(12).index.tolist()
TOP20 = LEAD20 + cand.drop(LEAD20).sort_values("families 2020-22", ascending=False).head(8).index.tolist()
r20 = rank_of(table_for(firms=TOP20)); R["20 firms scored (positions among the 10)"] = r20.reindex(TOP).rank()
ranks = pd.DataFrame(R)
rho = ranks.corrwith(score["rank"], method="spearman").rename("Spearman with our ranking")
rho.to_csv(OUT / "9_1_robustness.csv")
display(rho.round(2).to_frame())
display(Markdown(f"**Firms not in our ten that would enter the top 10 of the 20-firm ranking:** "
                 + ", ".join(SHORT[e] for e in r20.sort_values().index[:10] if e not in TOP) + "."))

# %% [markdown]
# **Reading.** Most variants correlate 0.7–0.99 with our ranking (median 0.79): the **top two and the bottom one do not move**, the middle reshuffles. The weakest agreement is with the window 2014–2018 (0.49), because the rising firms had very few families before 2019 (Huawei 5, ESS Tech and Sungrow about 20): for them the present score is a small-sample measure. Scoring 20 firms instead of 10 keeps the same leaders (Spearman 0.73 among our ten).
#
# ### 9.2 Rank intervals
# Two sources of uncertainty, simulated: **weights** (5,000 draws around ours, Dirichlet concentration 20, and 5,000 with no opinion on weights) and **portfolio noise** (500 bootstrap samples of each firm's families, recomputing influence, success and globalization). Median rank, 90% interval and probability of being in the top 3.

# %%
mc_c = S.monte_carlo_weights(table, WEIGHTS, concentration=20, seed=0)
mc_f = S.monte_carlo_weights(table, WEIGHTS, concentration=None, seed=1)
bs = S.bootstrap_ranks(lf, fam, TOP, len(fam), WEIGHTS, {"influence": "fwd5_norm", "success": "success_rel", "globalization": "offices"}, B=500, seed=2)
def summ(r, lab):
    return pd.DataFrame({f"{lab}: median": r.median(axis=1),
                         f"{lab}: 90% interval": r.quantile(.05, axis=1).astype(int).astype(str) + "–" + r.quantile(.95, axis=1).astype(int).astype(str),
                         f"{lab}: P(top 3)": (r <= 3).mean(axis=1)})
unc = result[["name", "rank"]].join([summ(mc_c, "weights around ours"), summ(mc_f, "any weights"), summ(bs, "bootstrap")])
unc.to_csv(OUT / "9_2_rank_uncertainty.csv"); display(unc.set_index("name").round(2))
fig, ax = plt.subplots(figsize=(9, 0.42 * len(TOP) + 1.6)); yy = np.arange(len(result))[::-1]
for lab, r, col, off in [("weights around ours", mc_c, NAVY, .14), ("bootstrap of families", bs, ORANGE, -.14)]:
    lo, hi, md = (r.quantile(q, axis=1).reindex(result.index) for q in (.05, .95, .5))
    ax.hlines(yy + off, lo, hi, color=col, lw=2.4, label=f"90% interval · {lab}"); ax.plot(md, yy + off, "o", color=col, ms=4)
ax.plot(result["rank"], yy, "|", color=GREY, ms=12, mew=2, label="our rank")
ax.set_yticks(yy, [SHORT[f] + ("  ↑" if f in RISING else "") for f in result.index]); ax.invert_xaxis(); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set(xlabel="rank (1 = best)", title="How stable is each rank?"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3)
fig.tight_layout(); fig.savefig(OUT / "9_2_rank_intervals.png", dpi=160); plt.show()

# %% [markdown]
# **Reading.** **ESS Tech and Sumitomo Electric are first or second in 98–100% of the simulations** (weights around ours and bootstrap); with any weights at all they stay in the top 3 in 70–80% of the draws. **Sungrow** is third with our weights (2–7) but fourth in the bootstrap (3–8), level with **Panasonic**. From fourth place down the intervals overlap almost completely (3–10), and **Lotte Chemical** stays at the bottom (8–10). For the quadrant: read the present score as a continuous axis, not as an exact rank.
#
# ## 10 · What does each firm invent? Technology profile
# Revealed technological advantage by segment (Step 1 §3.4) on the 2015–19 in-perimeter families: share of the firm's families in a segment ÷ share of all families in it. RTA > 1: the firm specialises in it.

# %%
RTA = S.rta(links, seg, TOP, set(fam.docdb_family_id))
seg_order = [s for s in seg[seg.docdb_family_id.isin(fam.docdb_family_id)].segment.value_counts().index if s in RTA.columns and RTA[s].notna().any()]
RTA = RTA[seg_order]; RTA.to_csv(OUT / "10_technology_profile_rta.csv")
fig, ax = plt.subplots(figsize=(12, 0.42 * len(TOP) + 2.4))
im = ax.imshow(np.log2(RTA.reindex(result.index).clip(lower=1 / 8).fillna(1 / 8)), cmap="PuOr_r", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(len(RTA.columns)), RTA.columns, rotation=40, ha="right", fontsize=8); ax.set_yticks(range(len(result)), [SHORT[f] for f in result.index], fontsize=8.5)
for i, f in enumerate(result.index):
    for j, s_ in enumerate(RTA.columns):
        v = RTA.loc[f, s_]
        if pd.notna(v) and v >= 2: ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white")
ax.set_title("Technology profile, 2015-19: RTA by segment (orange = specialised; number when RTA ≥ 2)"); fig.colorbar(im, ax=ax, shrink=.6, label="log2 RTA")
fig.tight_layout(); fig.savefig(OUT / "10_technology_profile.png", dpi=160); plt.show()
RTA.rename(index=SHORT).apply(lambda r: " · ".join(f"{k} ({v:.1f})" for k, v in r[r >= 1.5].sort_values(ascending=False).head(3).items()), axis=1).to_frame("specialisation (RTA ≥ 1.5)")

# %% [markdown]
# **Reading.** In 2015–19 half of the ten firms were **flow-battery** specialists: Sumitomo Electric, Lotte Chemical, Rongke Power and ESS Tech, and also LG and Panasonic, whose in-perimeter work of those years is mostly redox-flow membranes, electrolytes and cells (their lithium-ion cell patents fall outside the perimeter). **Sungrow** (battery management and power conversion) and **Huawei** (power conversion, RTA 4.7) work at the system level; **Siemens** on thermal storage (6.0) and power-to-X; **Toyota** in its in-perimeter families on hydrogen and alternative chemistries.
#
# ## 11 · Hand-off to Step 4: what the ten firms filed in 2020–2022
# Step 4 scores the newest filings with forward-looking signals (tutorial 50). Here only their size: in-perimeter families of 2020–22 and the change of each firm's share of the sector between the two periods.

# %%
f_new, _, lf_new = window_tables(NEWEST, TOP)
handoff = pd.DataFrame({"name": pd.Series(SHORT).reindex(TOP), "families 2015-19": n_fam, "families 2020-22": lf_new.groupby("entity").docdb_family_id.nunique().reindex(TOP).fillna(0).astype(int)})
handoff["share 2015-19 (%)"] = 100 * handoff["families 2015-19"] / len(fam); handoff["share 2020-22 (%)"] = 100 * handoff["families 2020-22"] / len(f_new)
handoff["share ratio (2020-22 / 2015-19)"] = handoff["share 2020-22 (%)"] / handoff["share 2015-19 (%)"]
print(f"In-perimeter families: {len(fam):,} in 2015-19, {len(f_new):,} in 2020-22 (sector x{len(f_new) / len(fam):.1f})")
handoff.sort_values("share ratio (2020-22 / 2015-19)", ascending=False).set_index("name").round(2)

# %% [markdown]
# **Reading.** The sector's in-perimeter families grew 1.2 times between the two periods. The four rising firms gained share (**Huawei ×6, Sungrow ×2.3, Toyota ×1.7, ESS Tech ×1.4**), while every present leader lost it: Siemens kept 60% of its share, Rongke and Sumitomo about 30%, LG and Panasonic 20%, and **Lotte Chemical almost stopped** (5 families). For the quadrant this points to **Leaders/Challengers among the flow-battery incumbents and Visionaries among the system players**, which Step 4 must confirm with its own signals.
#
# ## 12 · Cross-check with the market: who sells storage systems vs who patents
# Shares of global BESS system shipments in 2025 (Benchmark Mineral Intelligence, via Electrek); Wood Mackenzie ranks Tesla, Sungrow and BYD as the top integrators, with Chinese integrators at 76% of the market. Families are in-perimeter families of each period.

# %%
market = pd.DataFrame([("BYD", 13, r"^BYD$"), ("Tesla", 10, r"^TESLA$"), ("Sungrow", 9, r"^SUNGROW$"), ("CRRC Zhuzhou", 6, r"^CRRC$"), ("CATL", 6, r"^CATL$"),
                       ("HyperStrong", 6, r"HYPER ?STRONG"), ("Huawei", 5, r"^HUAWEI$"), ("Envision", 5, r"ENVISION"), ("Fluence", 4, r"^FLUENCE"), ("Sunwoda", 4, r"SUNWODA")],
                      columns=["firm", "BESS shipment share 2025 (%)", "rx"]).set_index("firm")
ents_all = pd.Series(lp_all.entity.unique())
matched = {k: ents_all[ents_all.str.contains(rx)].tolist() for k, rx in market.rx.items()}
for lab, win in [("families 2015-19", WINDOW), ("families 2020-22", NEWEST)]:
    market[lab] = [lp_all[lp_all.entity.isin(matched[k]) & lp_all.year.between(*win)].docdb_family_id.nunique() for k in market.index]
market["among our 10"] = [any(e in TOP for e in matched[k]) for k in market.index]
market = market.drop(columns="rx"); market.to_csv(OUT / "12_market_cross_check.csv"); market

# %% [markdown]
# **Reading.** Of the ten largest BESS integrators of 2025 only **Sungrow** and **Huawei** are among our ten (as rising firms). **Tesla has 6 in-perimeter families in 2015–19 and none in 2020–22**; BYD, HyperStrong, Envision, Fluence and Sunwoda have a handful each, CATL and CRRC are growing from small bases. Integrators compete on manufacturing scale, supply chains, software and project know-how, which they protect by secrecy and speed (Step 1 §5). The present score identifies **technology owners**; the market leaders that patent little are judged on market evidence in Step 6.
#
# ## 13 · Result and hand-off
# `outputs/step3_present_score.csv` is the input of Steps 4–5: one row per firm with the four indicators, their positions, the present score (RRF, 100 = first everywhere) and its uncertainty. For Enel the present score says that **the most valuable portfolios today are in flow batteries** (ESS Tech, Sumitomo Electric) and in **system-level power conversion** (Sungrow); whether they are targets or partners depends on Steps 4–6 (size, future score, fit with Enel).

# %%
final = result.join(inf_ref.drop(columns="influence (5 years)")).join(sg_ref.drop(columns=["success (vs office-year)", "globalization (offices)"])).join(volume_change).join(unc.drop(columns=["name", "rank"]))
final.to_csv(OUT / "step3_present_score.csv")
summary = {"window": WINDOW, "perimeter_families_in_window": int(len(fam)), "weights": WEIGHTS, "firms": [SHORT[f] for f in TOP],
           "leaders": [SHORT[f] for f in LEADERS], "rising": [SHORT[f] for f in RISING],
           "ranking": [SHORT[f] for f in result.index], "spearman_min": round(float(rho.min()), 2), "spearman_median": round(float(rho.median()), 2)}
json.dump(summary, open(OUT / "step3_summary.json", "w"), indent=1)
result.set_index("name")[["role", "families 2015-19", "present score (RRF)", "rank"]].round(1)

# %% [markdown]
# ## 14 · Limits
# - **Perimeter.** A text rule: safe (it removes mostly real errors) but partial (it leaves about three quarters of the hard false positives). The ranking is close to the one on all families (§9.1).
# - **Influence** leans on Chinese examiner citations (two thirds of the citing families are Chinese); the applicant-citation share shows who is cited by competitors.
# - **Success** mixes offices with different standards; the office × year correction makes firms comparable, but a firm that files only where grants are easy can still look good.
# - **Huawei and Sungrow** have small 2015–19 portfolios: their present score is uncertain (§9.2); their weight in the story comes from Step 4.
# - **Firms** are the audited Step 2 entities with ownership as of today (Toyota with PPES; Hitachi without the units it has sold).
# - The score measures **patent value**, not market position (§12).
