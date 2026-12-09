# %% [markdown]
# # Team 12 · Step 1 · General description of the sector
# **Utility-scale electricity storage · client Enel · PATSTAT PROD · 57,283 CORE + ENABLING families (Step 0)**
#
# Deck Step 1 (kick-off slide) and the course notebook `tutorial_0/02_step1_general_description.ipynb` ask four questions:
#
# | Question | How we answer it | Section |
# |---|---|---|
# | How big is the field, and is it growing, flat or declining? | families per priority year; growth compared with **all PATSTAT** and with a similar field (Y02E) | §2 |
# | Which technologies make up the field? Which classes dominate, how is the mix shifting? | CPC subclasses (fractional), **WIPO technology fields**, **technology segments** (storage technologies and enabling functions) | §3 |
# | Where is it happening? | filing offices (IP5 + PCT), **priority office**, **applicant and inventor countries** | §4 |
# | Is the field patent-heavy, or does it rely on secrecy? | patenting behaviour vs all patents and Y02E, plus the literature and company evidence | §5 |
#
# **This notebook is Luca's Step 1, revised.** What we kept and what we corrected:
#
# | In Luca's version | Problem | In this version |
# |---|---|---|
# | Families dated by the earliest priority claim, complete cohorts to 2022 | consistent idea, but the team window ends in 2023 | same definition as the tutorial (smallest `earliest_filing_year` of the PI members); completeness of 2023–2025 checked against all PATSTAT (§1.2); team window **2020–2023** |
# | Growth vs all patents switched off (`RUN_GLOBAL_BENCHMARK = False`) | a required comparison of tutorial 02 §7.2 was missing | PATSTAT-wide benchmark and Y02E benchmark extracted on TIP (§2.2) |
# | Applicant countries straight from `person_ctry_code` | **62% "Unknown"** over all years, 83% in 2020–23; China appeared at 2%, behind Korea, Japan and the US, which is wrong | country of each applicant from its corporate group, PATSTAT or the priority office (Step 2 entity resolution): China holds 80% of 2020–23 families (§4.3) |
# | No WIPO fields, no inventor countries | two items of the tutorial missing | WIPO 35 fields / 5 sectors (§3.3) and inventor countries (§4.4) |
# | CPC subclass mix only | CPC subclasses do not say *which storage technologies*; the 2026 H02J revision could bias H02J trends | revision check (§3.2: the H02J rise is real at subclass level), WIPO fields, and **technology segments** validated on two blind samples (§3.4–3.5) |
# | Appropriability: one company example (Fluence) | thin evidence | patenting behaviour vs all patents and Y02E, split by origin, + surveys + company and policy evidence (§5) |
# | Section 5 rebuilt applicant identities | duplicated Step 2 | identities come from Step 2 v2 (one source for the whole project) |
#
# Data: PATSTAT PROD exports made on TIP (`../tip/01_tip_extract_s23.py`, `../tip/tip_extract_s1.py`), in `../data_private/` (internal only).

# %%
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from IPython.display import display, Markdown
sys.path[:0] = ["../common", "../step2"]
import segments as SG, s2v2
warnings.filterwarnings("ignore", category=UserWarning)

DATA, OUT = Path("../data_private"), Path("outputs"); OUT.mkdir(exist_ok=True)
START, LAST = 1990, 2023                 # last complete priority year (see 1.2)
WINDOW, PAST = (2020, 2023), (2016, 2019)
NAVY, ORANGE, BLUE, GREEN, GREY, LIGHT, SHADE = "#002B49", "#EF7B00", "#4F7CA3", "#408C75", "#4A5A6A", "#D9E1E8", "#F3E2B8"
PAL = [NAVY, ORANGE, BLUE, GREEN, "#A23B72", "#A78621", "#69648B", "#B84D65", "#887565"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "figure.dpi": 110, "axes.prop_cycle": plt.cycler(color=PAL)})
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 70)

def shade(ax, start=LAST + 1, end=2025.5, label="incomplete"):
    ax.axvspan(start - .5, end, color=SHADE, alpha=.6, lw=0, label=label)

def save(fig, name):
    for ax in fig.axes:                                   # integer year ticks on time axes
        if "year" in ax.get_xlabel(): ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight"); plt.show()

apps = pd.read_csv(DATA / "apps.csv.gz", low_memory=False)
persons = pd.read_csv(DATA / "persons.csv.gz", low_memory=False)
step0 = pd.read_csv(DATA / "step0_primary_min.csv.gz")
bench_all = pd.read_csv(DATA / "benchmark_all.csv").set_index("year")
bench_y02e = pd.read_csv(DATA / "benchmark_y02e.csv").set_index("year")
wipo = pd.read_csv(DATA / "wipo.csv.gz"); wipo_names = pd.read_csv(DATA / "wipo_names.csv").set_index("techn_field_nr")
titles = json.load(open("../common/cpc_subclass_titles_2026_08.json"))

# %% [markdown]
# ## 1 · Unit of analysis and dates
# **Unit: the DOCDB family** (one invention, whatever the number of offices). **Date: the priority year**: the smallest `earliest_filing_year` among the family's patent-of-invention members, i.e. the first time the invention was filed anywhere (PW rule, tutorial 02 §3). The same calendar is used in Steps 2 and 3.

# %%
fam = s2v2.family_calendar(apps).merge(step0[["docdb_family_id", "final_label", "p_relevant", "cpc_codes"]], on="docdb_family_id", how="right")
pi = apps[apps.ipr_type.str.strip() == "PI"].copy(); pi["appln_auth"] = pi.appln_auth.str.strip(); pi["appln_kind"] = pi.appln_kind.str.strip()
print(f"{len(fam):,} families · {fam.year.isna().sum()} without a PI priority year · {(fam.year < START).sum()} before {START}")
fam[fam.year.between(START, 2025)].groupby("year").size().loc[2014:].to_frame("families").T

# %% [markdown]
# ### 1.1 Three ways to date the same sector (tutorial 02 §7.1)
# Families by priority year, applications by filing year, and families by first publication year. Publication comes about 18 months after priority, so it shifts the curve to the right.

# %%
yrs = range(START, 2026)
dating = pd.DataFrame({
    "families · priority year": fam.groupby("year").size(),
    "applications · filing year": pi[pi.docdb_family_id.isin(fam.docdb_family_id)].groupby("appln_filing_year").size(),
    "families · first publication year": fam.groupby("first_publn_year").size()}).reindex(yrs).fillna(0)
fig, ax = plt.subplots(figsize=(11, 4)); dating.plot(ax=ax, marker="o", ms=2.5); shade(ax)
ax.set(title="The same sector dated in three ways", xlabel="year", ylabel="count"); ax.legend(frameon=False); save(fig, "1_1_three_datings")
dating.loc[2016:2025].astype(int).T

# %% [markdown]
# ### 1.2 Which years are complete?
# Applications are published about 18 months after priority, then loaded into PATSTAT. The PATSTAT-wide count shows where truncation starts: 2023 (2.50 M families, +5% on 2022) and 2024 (2.65 M) follow the trend, while 2025 collapses (1.86 M; only 1.6% of its families have a PCT member, against 10–11% normally). So the **2024 count is close to complete, but its families are still growing** (national phases of PCT applications come 30 months after priority, grants and citations later), and 2025 is truncated. Following the team's window, **every growth figure uses complete years up to 2023**; 2024–2025 are shown shaded. The 2024 count (8,970 families, +30% on 2023) suggests that growth continues.

# %%
chk = pd.DataFrame({"all PATSTAT families": bench_all.families, "sector families": fam.groupby("year").size(),
                    "all PATSTAT: share with a PCT member (%)": 100 * bench_all.families_pct / bench_all.families}).loc[2018:2025]
chk.round(1).T

# %% [markdown]
# ## 2 · Volume: how big is the sector, and is it growing?
# ### 2.1 Families per priority year

# %%
n = fam.groupby("year").size().reindex(range(START, 2026), fill_value=0)
pct_fam = set(pi.loc[pi.appln_auth == "WO", "docdb_family_id"])
n_pct = fam[fam.docdb_family_id.isin(pct_fam)].groupby("year").size().reindex(n.index, fill_value=0)
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.bar(n.index, n.values, color=[NAVY if y <= LAST else "#B9C1C1" for y in n.index], label="families")
ax.plot(n_pct.index, n_pct.values, color=ORANGE, marker="o", ms=3, label="of which with a PCT application")
ax.axvspan(WINDOW[0] - .5, WINDOW[1] + .5, color=LIGHT, alpha=.5, zorder=0, label="analysis window")
ax.set(title="Utility-scale storage: DOCDB families per priority year", xlabel="priority year", ylabel="families"); ax.legend(frameon=False)
save(fig, "2_1_volume")
vol = pd.DataFrame({"families": n, "with PCT": n_pct, "PCT share %": 100 * n_pct / n.replace(0, np.nan)})
vol.loc[2010:2025].round(1).T

# %% [markdown]
# ### 2.2 Is the sector growing faster than patenting overall? (tutorial 02 §7.2)
# Three series with the **same unit and date rule** (patent-of-invention families, smallest earliest-filing year): the sector, **all PATSTAT**, and a similar field, **Y02E** (climate-change mitigation in energy generation, transmission and distribution; the tag under which most storage inventions also fall). We compare growth over the complete years and the sector's weight per 10,000 PATSTAT families.

# %%
cmp_ = pd.DataFrame({"sector": n, "all PATSTAT": bench_all.families, "Y02E": bench_y02e.families}).loc[2000:LAST]
idx = cmp_ / cmp_.loc[2010] * 100
cmp_.to_csv(OUT / "2_2_families_per_year.csv")
def cagr(s, a, b): return 100 * ((s[b] / s[a]) ** (1 / (b - a)) - 1)
growth = pd.DataFrame({"families 2010": cmp_.loc[2010], "families 2023": cmp_.loc[2023],
                       "CAGR 2010-2023 %": [cagr(cmp_[c], 2010, 2023) for c in cmp_],
                       "families 2016-19": cmp_.loc[PAST[0]:PAST[1]].sum(), "families 2020-23": cmp_.loc[WINDOW[0]:WINDOW[1]].sum()})
growth["growth 2016-19 → 2020-23 %"] = 100 * (growth["families 2020-23"] / growth["families 2016-19"] - 1)
growth.to_csv(OUT / "2_2_growth_vs_benchmarks.csv"); display(growth.round(1))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
idx.plot(ax=ax[0], color=[NAVY, GREY, GREEN], marker="o", ms=2.5); ax[0].axhline(100, color=GREY, lw=.6)
ax[0].set(title="Growth index (2010 = 100)", xlabel="priority year", yscale="log"); ax[0].legend(frameon=False)
per10k = 10000 * cmp_.sector / cmp_["all PATSTAT"]
ax[1].plot(per10k.index, per10k.values, color=NAVY, marker="o", ms=3); ax[1].set(title="Sector families per 10,000 PATSTAT families", xlabel="priority year")
save(fig, "2_2_growth_vs_all_patents")

# %% [markdown]
# **Reading.** Between 2010 and 2023 the sector grew **18.8% a year**, against **6.1%** for all PATSTAT and **9.0%** for Y02E. Its weight in world patenting rose from 6 to 28 families per 10,000. Over the team's window, 2020–23 has **+115%** families on 2016–19, against +11% for all patents and +57% for Y02E. This matches the IEA–EPO study of international patent families (2020): 14% annual growth for batteries and storage in 2005–2018 against 3.5% for all technologies. **Storage is a fast-growing field that gains weight in world patenting**, not a mature one.
#
# ### 2.3 Who drives the growth? First filings in China and elsewhere

# %%
by_origin = fam.assign(origin=np.where(fam.priority_office == "CN", "first filed in China", "first filed elsewhere")).pivot_table(index="year", columns="origin", values="docdb_family_id", aggfunc="count").reindex(range(2005, 2026)).fillna(0)
og = pd.DataFrame({o: {"families 2010": by_origin.loc[2010, o], "families 2023": by_origin.loc[2023, o], "CAGR 2010-2023 %": cagr(by_origin[o], 2010, 2023),
                       "growth 2016-19 → 2020-23 %": 100 * (by_origin.loc[2020:2023, o].sum() / by_origin.loc[2016:2019, o].sum() - 1)} for o in by_origin}).T
og.to_csv(OUT / "2_3_growth_by_origin.csv"); display(og.round(1))
fig, ax = plt.subplots(figsize=(10, 3.6)); by_origin.plot(ax=ax, color=[ORANGE, NAVY], marker="o", ms=2.5); shade(ax)
ax.set(title="Families by office of first filing", xlabel="priority year", ylabel="families"); ax.legend(frameon=False); save(fig, "2_3_growth_by_origin")

# %% [markdown]
# **Reading.** The boom is Chinese. Families first filed in China went from 105 in 2010 to 5,918 in 2023 (+36% a year; +199% between the two windows). Inventions first filed elsewhere grew from 625 to 971 (+3.4% a year), and were **flat between the two windows (+1%)**. For Enel this cuts two ways: in *volume*, the technology frontier has moved to China; the non-Chinese part of the field, where partners and targets outside the reach of the US and Chinese restrictions sit (Step 2, PEST), is stable rather than growing, so the competition for its best firms is about quality, not quantity (Step 3).
#
# ## 3 · Which technologies make up the field?
# ### 3.1 CPC subclasses (fractional counting, as in Luca's version and tutorial 02 §8.1)
# A family classified in four subclasses counts ¼ in each, so shares sum to 100%; *incidence* counts the family once in every subclass. Official titles: CPC 2026.08 (embedded by Luca).

# %%
sym = step0[["docdb_family_id", "cpc_codes"]].assign(cpc=step0.cpc_codes.fillna("").str.split("|")).explode("cpc")
sym["cpc"] = sym.cpc.str.replace(" ", "").str.upper(); sym = sym[sym.cpc.str.match(r"^[A-HY]\d{2}[A-Z]", na=False)]
sym["subclass"] = sym.cpc.str[:4]
sub = sym[["docdb_family_id", "subclass"]].drop_duplicates().merge(fam[["docdb_family_id", "year"]], on="docdb_family_id")
sub["w"] = 1 / sub.groupby("docdb_family_id").subclass.transform("size")
comp = sub[sub.year.between(START, LAST)]; n_comp = fam.year.between(START, LAST).sum()
rank = comp.groupby("subclass").agg(families=("docdb_family_id", "nunique"), family_equivalents=("w", "sum"))
rank["share_pct"] = 100 * rank.family_equivalents / n_comp; rank["incidence_pct"] = 100 * rank.families / n_comp
rank["title"] = [titles.get(c, "")[:90] for c in rank.index]
rank = rank.sort_values("family_equivalents", ascending=False); rank.to_csv(OUT / "3_1_cpc_subclasses.csv")
TOP = rank.index[:8].tolist(); display(rank.head(10).round(1))
mix = sub[sub.year.between(2000, 2025)].pivot_table(index="year", columns="subclass", values="w", aggfunc="sum", fill_value=0)
share = mix[TOP].div(n.loc[mix.index], axis=0) * 100; share["other"] = 100 - share.sum(axis=1)
fig, ax = plt.subplots(figsize=(11, 4.2)); ax.stackplot(share.index, share.T.values, labels=share.columns, colors=PAL[:8] + ["#C9D1D6"])
shade(ax); ax.set(title="Technology mix: fractional share of the top CPC subclasses", xlabel="priority year", ylabel="% of families", ylim=(0, 100))
ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False); save(fig, "3_1_cpc_mix")

# %% [markdown]
# ### 3.2 Is the rise of H02J real? The 2026 H02J revision
# PATSTAT PROD carries today's CPC. The 2026 revision of H02J (power networks and storage systems) replaced the indexing scheme H02J 2300 with H02J 2101/2103 and created new subgroups; the new symbols sit mostly on families filed from 2020. We recompute the H02J share **without the revised symbols**.

# %%
rev = sym.assign(revised=sym.cpc.str.match(SG.REVISED))
h = rev[rev.subclass == "H02J"].merge(fam[["docdb_family_id", "year"]], on="docdb_family_id")
h_all = h.groupby("year").docdb_family_id.nunique(); h_stable = h[~h.revised].groupby("year").docdb_family_id.nunique()
hh = pd.DataFrame({"any H02J symbol": 100 * h_all / n, "H02J without revised symbols": 100 * h_stable / n}).loc[2005:LAST]
fig, ax = plt.subplots(figsize=(9, 3.6)); hh.plot(ax=ax, color=[ORANGE, NAVY], marker="o", ms=3)
ax.set(title="Share of families with an H02J code", ylabel="% of families", xlabel="priority year"); ax.legend(frameon=False); save(fig, "3_2_h02j_revision")
hh.loc[[2010, 2015, 2019, 2020, 2023]].round(1).T

# %% [markdown]
# **Reading.** The two curves almost coincide: the revision changes *which* H02J symbols a family carries, not *whether* it has one. The rise of H02J, from 29% of families in 2010 to 66% in 2023, is **real**: inventions moved from the storage device to its connection to and control within the grid. The artefact matters only for growth measured on individual H02J subgroups, which Step 2 therefore avoids (Step 2 §6.1).
#
# ### 3.3 WIPO technology fields (tutorial 02 §8.2)
# WIPO's 35 fields and 5 sectors (`TLS230`, `TLS901`) give a coarse view that is the same for every sector and country. Each application's field weights sum to 1; a family takes the mean of its applications, so each family counts once.

# %%
wf = wipo.merge(wipo_names, left_on="techn_field_nr", right_index=True)
fw = wf.groupby(["docdb_family_id", "appln_id", "techn_field", "techn_sector"]).weight.sum().reset_index()
napp = fw.groupby("docdb_family_id").appln_id.nunique()
fw = fw.groupby(["docdb_family_id", "techn_field", "techn_sector"]).weight.sum().reset_index()
fw["weight"] = fw.weight / fw.docdb_family_id.map(napp)
fw = fw.merge(fam[["docdb_family_id", "year"]], on="docdb_family_id")
fw_c = fw[fw.year.between(START, LAST)]
sectors = fw_c.groupby("techn_sector").weight.sum() / fw_c.docdb_family_id.nunique() * 100
fields = (fw_c.groupby("techn_field").weight.sum() / fw_c.docdb_family_id.nunique() * 100).sort_values(ascending=False)
fields.to_csv(OUT / "3_3_wipo_fields.csv")
by_period = {p: fw[fw.year.between(*r)].groupby("techn_field").weight.sum() / fw[fw.year.between(*r)].docdb_family_id.nunique() * 100
             for p, r in [("2010-15", (2010, 2015)), ("2016-19", PAST), ("2020-23", WINDOW)]}
display(pd.DataFrame(by_period).reindex(fields.index[:10]).round(1))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sectors.sort_values().plot.barh(ax=ax[0], color=NAVY); ax[0].set(title=f"WIPO technology sectors, {START}-{LAST}", xlabel="% of families")
fields.head(10).sort_values().plot.barh(ax=ax[1], color=BLUE); ax[1].set(title="Top 10 WIPO fields", xlabel="% of families")
save(fig, "3_3_wipo")

# %% [markdown]
# **Reading.** Two thirds of the field sits in *electrical machinery, apparatus, energy*, as expected. The mix moves towards **digital**: *IT methods for management* rose from 0.9% (2010–15) to 5.7% (2020–23) and *computer technology* from 0.7% to 3.7%, while *engines, pumps, turbines* (pumped hydro, CAES machinery) fell from 15.8% to 10.1%.
#
# ### 3.4 Technology segments: which storage technologies and which enabling functions?
# CPC subclasses mix technologies (Y02E holds batteries, pumped hydro and thermal storage alike). To answer the client's questions *which technologies make up the field* and *which segments grow*, each family is assigned to **storage technologies** and **enabling functions** with transparent rules on its title/abstract and on stable CPC codes (`common/segments.py`; multi-label). The rules were checked on two blind samples judged by an independent reviewer (§3.5).

# %%
txt = step0[["docdb_family_id", "cpc_codes"]].assign(text=(step0.appln_title.fillna("") + ". " + step0.appln_abstract.fillna("")).str.lower())
seg = SG.segments(txt); seg.to_csv(OUT / "family_segments.csv", index=False)
roles = dict((s[0], s[1]) for s in SG.SEGMENTS)
sy = seg.merge(fam[["docdb_family_id", "year"]], on="docdb_family_id")
seg_year = sy[sy.year.between(2005, 2025)].groupby(["year", "segment"]).docdb_family_id.nunique().unstack(fill_value=0)
seg_share = seg_year.div(n.loc[seg_year.index], axis=0) * 100
g = SG.growth_table(seg, fam); g["role"] = g.index.map(roles); g["coverage_note"] = ""
g.to_csv(OUT / "3_4_segment_growth.csv"); display(g.round(1))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), sharey=False)
for ax, role in zip(axes, ["storage technology", "enabling function"]):
    cols = [c for c in seg_share.columns if roles[c] == role]
    seg_share.loc[2005:2025, cols].plot(ax=ax, marker="o", ms=2); shade(ax)
    ax.set(title=f"{role.capitalize()}: share of the year's families", xlabel="priority year", ylabel="% of families"); ax.legend(frameon=False, fontsize=8)
save(fig, "3_4_segments_over_time")

# %% [markdown]
# **Reading.** *Grid control & energy management* is the largest and one of the fastest-growing segments (46% of 2020–23 families, +194%): the field is moving from *how to store* to *how to operate storage in the grid*. Among storage technologies, batteries remain the largest (39%) but grow less than the sector (+71% vs +115%); **long-duration and non-battery technologies grow faster** (compressed/liquid air +182%, flywheel and gravity +168%, pumped hydro +147%, thermal +135%), and hydrogen grows from a small base (+332%). **Flow batteries (+22%), sodium and other non-lithium chemistries (+27%) and supercapacitors (+59%) lose share.** Safety and thermal management grows fastest among enabling functions (+295%), in line with the new safety rules (EU Batteries Regulation Art. 12, Step 2 PEST). Li-ion counts only families that name the chemistry (many battery-system patents do not).
#
# ### 3.5 How reliable are the segment rules? (blind validation)
# Two checks by an independent reviewer (`../common/validate_segments.py`): (a) **precision**: 12 families drawn from each segment's hits, judged *belongs / partly / does not belong*; (b) **recall**: 150 random families of 2016–2023 tagged from scratch with all applicable segments, without seeing the rules' output. The first round exposed loose rules (supercapacitor CPC codes on battery materials, *container* and *cabinet* as safety words, *hydrogen* matching flow-battery side reactions, H02J-free hydro codes); the rules were tightened and re-scored. `old_*` = first rules, `new_*` = final rules on the items they still select; recall and `precision_random` = final rules on the random sample. Recall was measured on the sample used to tune the rules, so it is slightly optimistic.

# %%
val_path = Path("../data_private/seg_validation_summary.csv")
if val_path.exists():
    val = pd.read_csv(val_path, index_col=0); display(val.round(2))
    val.to_csv(OUT / "3_5_segment_validation.csv")
else:
    print("Validation summary not found (run the validation step).")

# %% [markdown]
# **Reading.** With the final rules every segment reaches a lenient precision of at least 0.75 on its own hits (most 0.86–1.00), except pumped hydro (0.62, because examiners put the pumped-storage code F03B 13/06 on some plain hydro systems; 0.83 on the random sample). Recall on the random sample is 0.70–1.00, except the small non-lithium class (1 of 3). Segment trends are therefore reliable for the large segments; for the small ones (non-lithium, supercapacitors, pumped hydro) read them as indicative.
#
# ### 3.6 CORE and ENABLING over time
# CORE = the storage system itself; ENABLING = what makes it work (control, conversion, integration). Labels come from the Step-0 classifier.

# %%
roles_y = fam.pivot_table(index="year", columns="final_label", values="docdb_family_id", aggfunc="count").reindex(range(2000, 2026)).fillna(0)
fig, ax = plt.subplots(figsize=(10, 3.6)); roles_y.plot(ax=ax, color=[NAVY, ORANGE], marker="o", ms=2.5); shade(ax)
ax.set(title="CORE and ENABLING families per priority year", xlabel="priority year", ylabel="families"); ax.legend(frameon=False); save(fig, "3_6_core_enabling")
(roles_y.div(roles_y.sum(axis=1), axis=0) * 100).loc[[2010, 2015, 2019, 2023]].round(1).T

# %% [markdown]
# **Reading.** ENABLING families (control, conversion, integration) went from 48% of the field in 2010 to 74% in 2023, the same shift seen in H02J and in the segments.
#
# ## 4 · Where is it happening?
# ### 4.1 Filing offices: where protection is sought (IP5 + PCT)
# Family level: how many inventions are protected at each office (one family is usually filed at several offices, so counts overlap).

# %%
off = pi[pi.docdb_family_id.isin(fam.docdb_family_id)][["docdb_family_id", "appln_auth"]].drop_duplicates().merge(fam[["docdb_family_id", "year"]], on="docdb_family_id")
ip5 = off[off.appln_auth.isin(["CN", "US", "EP", "JP", "KR", "WO"])].groupby(["year", "appln_auth"]).docdb_family_id.nunique().unstack(fill_value=0).loc[2000:2025]
inc = (off[off.year.between(*WINDOW)].groupby("appln_auth").docdb_family_id.nunique() / fam.year.between(*WINDOW).sum() * 100).sort_values(ascending=False)
inc.head(10).round(1).to_frame("% of 2020-23 families filed at the office").T.to_csv(OUT / "4_1_offices_2020_23.csv")
fig, ax = plt.subplots(figsize=(10.5, 4)); ip5.plot(ax=ax, marker="o", ms=2.5); shade(ax)
ax.set(title="Families with at least one application at each IP5 office or via the PCT", xlabel="priority year", ylabel="families", yscale="log"); ax.legend(frameon=False, ncol=3)
save(fig, "4_1_ip5_offices"); inc.head(10).round(1).to_frame("% of 2020-23 families").T

# %% [markdown]
# **Reading.** 86% of 2020–23 families include a Chinese application; 12% use the PCT route, 10% reach the US, 8% the EPO, 7% Japan and 6% Korea. Protection outside the inventor's home country is the exception.
#
# ### 4.2 Priority office: where inventions are first filed
# The office of the first filing is a good proxy for the **origin** of the invention (tutorial 02, *Where*; textbook ch. 8: "the priority office tells the origin"). It is available for every family.

# %%
po = fam[fam.year.between(2000, LAST)].assign(po=lambda d: d.priority_office.where(d.priority_office.isin(["CN", "US", "JP", "KR", "EP", "DE", "WO"]), "other"))
po_share = po.groupby(["year", "po"]).size().unstack(fill_value=0); po_share = po_share.div(po_share.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(10.5, 4)); ax.stackplot(po_share.index, po_share.T.values, labels=po_share.columns, colors=PAL[:len(po_share.columns)])
ax.set(title="Office of first filing (origin of the invention)", xlabel="priority year", ylabel="% of families", ylim=(0, 100)); ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
save(fig, "4_2_priority_office"); po_share.loc[[2005, 2010, 2015, 2019, 2023]].round(1)

# %% [markdown]
# ### 4.3 Applicant countries (fractional counts), corrected
# **Luca's version** read `person_ctry_code` directly: 62% of the family weight was "Unknown", China came out at 2% and the US first, because PATSTAT leaves the country empty for most Chinese applicants. Here each applicant gets the country of its **Step 2 v2 entity**: corporate group → PATSTAT country → priority office of its families. A family with applicants from two countries counts ½ each (tutorial 02 §4).

# %%
p_map, links, ent = s2v2.resolve(persons[persons.appln_id.isin(pi.appln_id)], fam.dropna(subset=["year"]))
lc = links.merge(ent[["country"]], left_on="entity", right_index=True)
lc["country"] = lc.country.replace("", "unknown")
lc = lc.drop_duplicates(["docdb_family_id", "country"]); lc["w"] = 1 / lc.groupby("docdb_family_id").country.transform("size")
raw = persons[(persons.applt_seq_nr > 0) & persons.appln_id.isin(pi.appln_id)][["docdb_family_id", "person_id", "person_ctry_code"]].drop_duplicates()
raw["country"] = raw.person_ctry_code.fillna("").str.strip().replace("", "unknown")
raw = raw.drop_duplicates(["docdb_family_id", "country"]); raw["w"] = 1 / raw.groupby("docdb_family_id").country.transform("size")
def country_share(d, period):
    z = d[["docdb_family_id", "country", "w"]].merge(fam[["docdb_family_id", "year"]], on="docdb_family_id"); z = z[z.year.between(*period)]
    return z.groupby("country").w.sum() / z.docdb_family_id.nunique() * 100
cs = pd.DataFrame({"Luca (raw PATSTAT), 2020-23": country_share(raw, WINDOW), "corrected, 2016-19": country_share(lc, PAST),
                   "corrected, 2020-23": country_share(lc, WINDOW)}).fillna(0).sort_values("corrected, 2020-23", ascending=False)
cs.to_csv(OUT / "4_3_applicant_countries.csv"); display(cs.head(12).round(1))
cy = lc[["docdb_family_id", "country", "w"]].merge(fam[["docdb_family_id", "year"]], on="docdb_family_id"); cy = cy[cy.year.between(2000, LAST)]
top_c = cs.index[:6].tolist()
cyp = cy.assign(c=cy.country.where(cy.country.isin(top_c), "other")).groupby(["year", "c"]).w.sum().unstack(fill_value=0)
cyp = cyp.div(cyp.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(10.5, 4)); ax.stackplot(cyp.index, cyp.T.values, labels=cyp.columns, colors=PAL[:len(cyp.columns)])
ax.set(title="Applicant countries (fractional share of families, corrected)", xlabel="priority year", ylabel="%", ylim=(0, 100)); ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
save(fig, "4_3_applicant_countries")

# %% [markdown]
# ### 4.4 Inventor countries: where the research is done
# Inventor country from PATSTAT; when empty, the priority office of the family (an invention first filed in China was almost always made there). A gap between applicant and inventor countries can reveal foreign R&D centres (tutorial 02 §9.2). **Caveat:** most inventor countries come from the priority office (see the print below), so the comparison is informative mainly for families whose inventor countries are in PATSTAT; the second table restricts to those.

# %%
inv = persons[(persons.invt_seq_nr > 0) & persons.appln_id.isin(pi.appln_id)][["docdb_family_id", "person_id", "person_ctry_code"]].drop_duplicates()
inv = inv.merge(fam[["docdb_family_id", "priority_office", "year"]], on="docdb_family_id")
inv["country"] = inv.person_ctry_code.fillna("").str.strip()
fill = inv.country.eq("") & ~inv.priority_office.isin(["EP", "WO"])
inv.loc[fill, "country"] = inv.loc[fill, "priority_office"]; inv["country"] = inv.country.replace("", "unknown")
print(f"Inventor countries: {100 * (inv.person_ctry_code.fillna('').str.strip() != '').mean():.0f}% from PATSTAT, {100 * fill.mean():.0f}% from the priority office")
inv = inv.drop_duplicates(["docdb_family_id", "country"]); inv["w"] = 1 / inv.groupby("docdb_family_id").country.transform("size")
inv_s = country_share(inv[["docdb_family_id", "country", "w"]], WINDOW).rename("inventors, 2020-23")
gap = pd.concat([cs["corrected, 2020-23"].rename("applicants, 2020-23"), inv_s], axis=1).fillna(0)
gap["applicants − inventors (pp)"] = gap.iloc[:, 0] - gap.iloc[:, 1]
gap.sort_values("applicants, 2020-23", ascending=False).to_csv(OUT / "4_4_applicants_vs_inventors.csv")
display(gap.sort_values("applicants, 2020-23", ascending=False).head(10).round(1))
known = set(inv.loc[inv.person_ctry_code.fillna("").str.strip() != "", "docdb_family_id"])
gap_k = pd.concat([country_share(lc[lc.docdb_family_id.isin(known)], WINDOW).rename("applicants"), country_share(inv[inv.docdb_family_id.isin(known)][["docdb_family_id", "country", "w"]], WINDOW).rename("inventors")], axis=1).fillna(0)
gap_k["applicants − inventors (pp)"] = gap_k.applicants - gap_k.inventors
display(Markdown(f"**Families with PATSTAT inventor countries only** ({len(known & set(fam.loc[fam.year.between(*WINDOW), 'docdb_family_id'])):,} families, 2020-23)"))
gap_k.sort_values("applicants", ascending=False).head(10).round(1)

# %% [markdown]
# **Reading.** The field is **Chinese-led**: 80% of 2020–23 families have Chinese applicants (58% in 2016–19) and 86% of 2023 families were first filed in China, against 14% in 2010 and 39% in 2015. Japan (5%), Korea and the US (4% each) and Germany (2%) follow; their shares halved between the two windows because China grew so fast, not because they shrank (§2.3). Luca's raw count put China at 2%: the country field is empty for most Chinese applicants. Applicant and inventor countries match closely, but the first table is partly circular (76% of inventor countries come from the priority office). On the families with PATSTAT inventor countries (second table, mostly non-Chinese filings), **Japanese applicants use more foreign inventors** (applicant share 19.4% vs inventor share 13.7%), and so, to a lesser extent, do US and German ones: signs of R&D centres abroad. Part of the gap may come from the 11% of inventor weight still without a country, so read it as an upper bound.
#
# ## 5 · Is the field patent-heavy, or does it rely on secrecy?
# There is no direct measure of secrecy in patent data; the tutorial asks to compare with other evidence. We combine three kinds of evidence.
#
# **(a) Patenting behaviour compared with all patents and with Y02E.** If inventions are valuable enough to protect abroad, firms extend them (PCT, several offices): costly protection signals that patents matter (textbook ch. 8, *family size*).

# %%
fam_off = off.groupby("docdb_family_id").appln_auth.apply(lambda s: s[s != "WO"].nunique())
beh = pd.DataFrame({
    "sector: % with PCT": 100 * n_pct / n, "all PATSTAT: % with PCT": 100 * bench_all.families_pct / bench_all.families, "Y02E: % with PCT": 100 * bench_y02e.families_pct / bench_y02e.families,
    "sector: offices per family": fam.assign(o=fam.docdb_family_id.map(fam_off)).groupby("year").o.mean(),
    "all PATSTAT: offices per family": bench_all.mean_offices, "Y02E: offices per family": bench_y02e.mean_offices}).loc[2005:LAST]
beh.to_csv(OUT / "5_patenting_behaviour.csv")
non_cn = fam[fam.priority_office != "CN"].assign(o=lambda d: d.docdb_family_id.map(fam_off), pct=lambda d: d.docdb_family_id.isin(pct_fam))
nc = non_cn.groupby("year").agg(pct=("pct", "mean"), offices=("o", "mean")).loc[2005:LAST]
non_cn_cn = fam[fam.priority_office == "CN"].assign(pct=lambda d: d.docdb_family_id.isin(pct_fam)).groupby("year").pct.mean()
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for c, col in zip(["sector: % with PCT", "all PATSTAT: % with PCT", "Y02E: % with PCT"], [NAVY, GREY, GREEN]): ax[0].plot(beh.index, beh[c], color=col, marker="o", ms=2.5, label=c.split(":")[0])
ax[0].plot(nc.index, 100 * nc.pct, color=ORANGE, ls="--", label="sector, non-Chinese first filings"); ax[0].set(title="Families with a PCT application (%)", xlabel="priority year"); ax[0].legend(frameon=False, fontsize=8)
for c, col in zip(["sector: offices per family", "all PATSTAT: offices per family", "Y02E: offices per family"], [NAVY, GREY, GREEN]): ax[1].plot(beh.index, beh[c], color=col, marker="o", ms=2.5, label=c.split(":")[0])
ax[1].plot(nc.index, nc.offices, color=ORANGE, ls="--", label="sector, non-Chinese first filings"); ax[1].set(title="Offices per family", xlabel="priority year"); ax[1].legend(frameon=False, fontsize=8)
save(fig, "5_patenting_behaviour")
beh.loc[[2010, 2015, 2019, 2023]].round(2).T

# %% [markdown]
# **Reading.** Taken as a whole, the sector looks *less* internationally protected every year (PCT share from 38% in 2010 to 9% in 2023, below all patents). This is a **change of mix**, not of behaviour. Inventions first filed **outside China** keep 43–49% PCT shares and 2.0–2.4 offices per family, about four times the PATSTAT average and stable over time: their owners pay to protect them in several markets, a sign that **patents matter to them**. Inventions first filed in China stay at home (2.5% PCT, 1.03 offices per family): part of this volume answers domestic incentives rather than a need for protection (in China, provincial patent subsidies raised application counts by more than 30% and filing subsidies drew lower-quality applications, Dang & Motohashi, 2015; later studies find more mixed effects on quality). So **a single-office Chinese family is not worth a multi-office family** (textbook ch. 8 on family size as a value signal; Step 3 weighs inventions by value).
#
# **(b) Survey evidence.** Large surveys of R&D managers find that, in most manufacturing industries, **secrecy and lead time are rated as more effective than patents**, especially for **process** innovations (Cohen, Nelson & Walsh, 2000, 1,478 US R&D labs; Arundel, 2001, European CIS data), while patents matter more for product innovations and are used strategically to block rivals and to gain bargaining power in negotiations.
#
# **(c) Evidence from the sector.**
# - *Cell and material makers patent heavily.* The IEA–EPO study (2020) counts over 65,000 international patent families in electricity storage since 2000, about 90% of them on batteries, with Japanese and Korean firms in the lead; our data show the same firms (Toyota/PPES, Panasonic, GS Yuasa, LG, Samsung, Sumitomo Electric) filing in 3–4 offices per invention (Step 3).
# - *System integrators protect software and know-how.* Fluence, a leading BESS integrator, reports in its 10-K that it relies on trade secrets and confidentiality agreements for know-how, software, test methods and algorithms (Luca's example). Tesla, the other leading integrator, pledged in 2014 not to sue anyone using its patents in good faith, a sign that its advantage lies in manufacturing scale and speed rather than in patents. Neither appears among the top patent holders in our data (Step 2).
# - *States treat manufacturing know-how as a strategic secret.* In July 2025 China added LFP and LMFP cathode preparation technologies to its catalogue of restricted technology exports: the process know-how behind the dominant storage chemistry is guarded by export control, not disclosed in patents abroad.
#
# References: Cohen, Nelson & Walsh (2000), NBER WP 7552; Arundel (2001), *Research Policy* 30(4): 611–624; IEA & EPO (2020), *Innovation in batteries and electricity storage*; Dang & Motohashi (2015), *China Economic Review* 35: 137–155; Fluence Energy, Form 10-K; Tesla, "All Our Patent Are Belong To You" (12 June 2014); MOFCOM & MOST catalogue revision (15 July 2025).
#
# **Answer for the deck.** Utility-scale storage is **patent-intensive and fast-growing**, but the patent record is **uneven across the value chain**: cells, materials and power electronics are heavily patented (product innovations, global families), whereas manufacturing processes, BMS/EMS software and integration know-how rely more on secrecy and lead time. Two consequences for Enel: (1) patent counts will **overstate** Chinese state-owned grid companies, whose filings are mostly domestic and numerous, and **understate** software-driven integrators such as Fluence or Tesla; (2) in Steps 3–6, patent indicators must be read together with market evidence.
#
# ## 6 · Key numbers for the deck

# %%
y23, y16 = growth.loc["sector"], growth.loc["all PATSTAT"]
keys = {
    "families (Step 0 primary set)": f"{len(fam):,}",
    f"families {WINDOW[0]}-{WINDOW[1]}": f"{fam.year.between(*WINDOW).sum():,}",
    "growth 2016-19 → 2020-23 (sector / all PATSTAT / Y02E)": f"{growth.loc['sector', 'growth 2016-19 → 2020-23 %']:.0f}% / {growth.loc['all PATSTAT', 'growth 2016-19 → 2020-23 %']:.0f}% / {growth.loc['Y02E', 'growth 2016-19 → 2020-23 %']:.0f}%",
    "CAGR 2010-2023 (sector / all PATSTAT / Y02E)": f"{growth.loc['sector', 'CAGR 2010-2023 %']:.1f}% / {growth.loc['all PATSTAT', 'CAGR 2010-2023 %']:.1f}% / {growth.loc['Y02E', 'CAGR 2010-2023 %']:.1f}%",
    "sector families per 10,000 PATSTAT families (2010 → 2023)": f"{per10k.loc[2010]:.1f} → {per10k.loc[2023]:.1f}",
    "top CPC subclasses (share)": ", ".join(f"{c} {rank.loc[c, 'share_pct']:.0f}%" for c in TOP[:4]),
    "fastest-growing storage technologies 2016-19 → 2020-23": ", ".join(f"{k} +{v:.0f}%" for k, v in g[g.role == "storage technology"].growth_pct.nlargest(3).items()),
    "fastest-growing enabling functions": ", ".join(f"{k} +{v:.0f}%" for k, v in g[g.role == "enabling function"].growth_pct.nlargest(2).items()),
    "growth 2016-19 → 2020-23, first filed in China / elsewhere": f"{og.loc['first filed in China', 'growth 2016-19 → 2020-23 %']:.0f}% / {og.loc['first filed elsewhere', 'growth 2016-19 → 2020-23 %']:.0f}%",
    "PCT share 2023, first filed outside China / in China": f"{100 * nc.loc[2023, 'pct']:.0f}% / {100 * non_cn_cn.loc[2023]:.1f}%",
    "applicant countries 2020-23 (corrected)": ", ".join(f"{c} {v:.0f}%" for c, v in cs["corrected, 2020-23"].head(5).items()),
    "families with a PCT application 2023 (sector / all PATSTAT)": f"{beh.loc[2023, 'sector: % with PCT']:.1f}% / {beh.loc[2023, 'all PATSTAT: % with PCT']:.1f}%",
}
pd.Series(keys).to_frame("value").to_csv(OUT / "6_key_numbers.csv"); pd.Series(keys).to_frame("value")

# %% [markdown]
# ## 7 · Limits
# - The sector is the Step-0 classifier's selection (AI-assisted labels, measured on blind samples): counts are estimates of the sector, not a census.
# - Chinese filings are numerous and mostly domestic; part of the growth reflects China's patenting boom in every field (all-PATSTAT benchmark), and family counts weigh a Chinese utility-model-like invention as much as a quadrilateral one.
# - CPC trends in H02J are partly a classification artefact (§3.2); the technology segments are more robust but rule-based (validation in §3.5).
# - 2024–2025 are incomplete and never used for growth.
