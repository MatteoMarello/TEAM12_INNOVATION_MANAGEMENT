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
# # Team 12 · Step 6 · Whom, and how? The recommendation to Enel
# **Sector:** utility-scale electricity storage · **Client:** Enel
#
# **What the course asks.** Kick-off slide, Step 6: *pick the most promising company on the quadrant, understand why it is
# strong, and tell the client what to do* — **choose** (from the quadrant, not from fame), **explain** (core competences:
# access to many markets, customer value, hard to imitate: RTA, citation centrality, persistence), **recommend** (acquire or
# partner, weighing fit with the client's competences and complementary assets, Teece 1986; three arguments backed by data;
# two risks; answer the client's three questions). The Step 6 lecture (7 Dec) adds the method: map the client **AS-IS →
# TO-BE**; *the category follows from the client's gap, not from the ranking*; **VRIO** with patent evidence; scope, size,
# experience, ambidexterity; core / non-core specialised / non-core generic → **make or buy / ally / buy from the market**;
# acquirer–target **overlap**; time; risks.
#
# **Inputs.** Steps 3–5 (present score, future score, quadrant); Enel's own patent families (PATSTAT,
# `tip/03_tip_extract_client.py`); market and regulatory facts, each with its source.

# %%
import sys, json, re
from pathlib import Path
sys.path[:0] = ["../common", "../step2", "../step3", "../step4"]
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import s3 as S, s4, segments as SG

DATA, OUT = Path("../data_private"), Path("outputs")
OUT.mkdir(exist_ok=True)
NAVY, ORANGE, BLUE, GREEN, GREY, MID, LIGHT = "#002B49", "#EF7B00", "#4F7CA3", "#408C75", "#4A5A6A", "#8A9AAB", "#D9E1E8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 110})
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)

step0 = pd.read_csv(DATA / "step0_primary_min.csv.gz", usecols=["docdb_family_id", "cpc_codes", "appln_title", "appln_abstract"])
apps = pd.read_csv(DATA / "apps.csv.gz", low_memory=False)
links = pd.read_csv(DATA / "entity_links.csv")
fcit = pd.read_csv(DATA / "fcit.csv.gz")
seg = pd.read_csv("../step1/outputs/family_segments.csv")
feat = pd.read_csv(DATA / "s4/features.csv.gz", index_col=0)
client = pd.read_csv(DATA / "s4/client_families.csv")
present = pd.read_csv("../step3/outputs/step3_present_score.csv").set_index("entity")
future = pd.read_csv("../step4/outputs/step4_future_score.csv", index_col=0)
quad = pd.read_csv("../step5/outputs/step5_quadrant.csv", index_col=0)
FIRMS = present.index.tolist(); NAME = present.name.to_dict()
PERIM = set(feat.index[feat.perimeter])
lp = links[links.docdb_family_id.isin(PERIM)].drop_duplicates(["docdb_family_id", "entity"])

# %% [markdown]
# ## 1 · The client: from AS-IS to TO-BE
# ### 1.1 What Enel patents (AS-IS)
# Enel's 255 patent families (Enel group and Endesa, 1990–2024) grouped by technology area from their CPC main groups
# (a family can fall in more than one area).

# %%
AREAS = [("grid control, smart grids, metering", r"^(H02J(3|13)|Y04S|G05B|G05F|H02H|G01R|H04Q9)"),
         ("EV charging and e-mobility", r"^(B60L|Y02T90|H02J7)"),
         ("electricity storage", r"^(H01M|Y02E60|F28D20|H01G11|F03G)"),
         ("solar PV", r"^(H02S|H10F|H01L31|F24S|Y02E10)"),
         ("wind, hydro and generation", r"^(F03D|F03B|F05B|F01K|F02C|F22B|F23)"),
         ("digital services", r"^(G06Q|G06F|H04L|H04W|G06N)"),
         ("water, materials, lighting and other", r".")]
cg = client.assign(g=client.cpc_groups.fillna("").str.split("|")).explode("g")
cg = cg[cg.g.str.len() > 0]
def area_of(code):
    for name, rx in AREAS:
        if re.match(rx, code):
            return name
cg["area"] = cg.g.map(area_of)
cg_all = cg.copy()                                    # all of Enel's codes, for the overlap of §2
cg = cg[~(cg.area.eq("water, materials, lighting and other") & cg.g.str.startswith("Y"))]      # Y tags are not technologies
specific = set(cg.loc[cg.area != "water, materials, lighting and other", "docdb_family_id"])
cg = cg[(cg.area != "water, materials, lighting and other") | ~cg.docdb_family_id.isin(specific)]   # "other" = nothing else
asis = pd.DataFrame({"families (all years)": cg.groupby("area").docdb_family_id.nunique(),
                     "families 2015-2024": cg[cg.priority_year >= 2015].groupby("area").docdb_family_id.nunique()}) \
         .reindex([a for a, _ in AREAS]).fillna(0).astype(int)
asis["share of Enel's families 2015-24 (%)"] = (100 * asis["families 2015-2024"] / client[client.priority_year >= 2015].docdb_family_id.nunique()).round(0)
in_sector = client.docdb_family_id.isin(feat.index).sum(); in_perim = client.docdb_family_id.isin(PERIM).sum()
print(f"Enel families: {len(client)} (since {client.priority_year.min()}); in our Step-0 sector: {in_sector}; in the utility-scale perimeter: {in_perim}")
asis.to_csv(OUT / "1_enel_portfolio_by_area.csv")
asis

# %% [markdown]
# **Reading.** Enel patents what it operates: grid control and smart grids (meters, protection, network automation), EV
# charging (Enel X Way) and generation. Only **4 of its 255 families** fall in our sector, all in the perimeter: Enel builds
# and runs storage plants but **buys the technology** (cells, systems, power conversion) from suppliers.
#
# ### 1.2 Where Enel is going (TO-BE)
# From Enel's plans and the market (sources at the end of the notebook):
# - **Storage at scale, longer duration.** 2.3 GW of new battery storage in 2025–27 (Capital Markets Day 2024); more than half
#   of the 10 GWh of Italy's first MACSE storage auction (2025) and 7.3 GWh of 16 GWh in the second (Nov 2026), where every
#   winning project stores 5.7 to 8 hours.
# - **Flexibility as a business.** Enel X already manages more than 10 GW of flexibility in over 110 programmes and runs
#   one of Europe's largest charging networks (60,000 public points): batteries on wheels and behind the meter are a resource
#   it can aggregate.
# - **A new constraint.** Since 2026 the European Commission excludes from EU funding solar and storage projects whose
#   inverters or power conversion systems come from "high-risk" countries (China first), and asks member states to apply the
#   rule to national funds.
#
# **AS-IS → TO-BE map** (Step 6 lecture: unit = a technology of the client; x = appropriability, how much value Enel keeps;
# y = competitive position, basic → differentiating; arrows = what Enel must learn).

# %%
MAP = pd.DataFrame([
    ["grid control & flexibility aggregation", "high (Enel X platforms, grid data)", "differentiating", "differentiating", "extend to vehicle and second-life batteries: learn"],
    ["battery storage systems (BESS)", "low (bought turnkey)", "basic", "differentiating", "learn system know-how; secure non-high-risk supply"],
    ["power conversion (PCS, inverters)", "low (bought, often Chinese)", "basic", "basic but constrained", "replace high-risk suppliers"],
    ["long-duration storage (> 6 h)", "none", "absent", "emerging", "option: watch, pilot"],
    ["EV charging (Enel X Way)", "medium (network, software)", "differentiating", "differentiating", "turn chargers into grid assets (V2G)"],
    ["thermal generation", "medium", "basic", "decline", "decommission"]],
    columns=["technology of the client", "appropriability today", "position AS-IS", "position TO-BE", "arrow"])
MAP.to_csv(OUT / "1_asis_tobe_map.csv", index=False)
MAP

# %%
XY = {  # (appropriability today, position AS-IS, position TO-BE, label offset)
    "grid control & flexibility aggregation": (2.4, 2.2, 2.45, (8, -16)),
    "battery storage systems (BESS)": (0.9, 1.0, 2.2, (8, -16)),
    "power conversion (PCS, inverters)": (0.35, 1.25, 1.35, (-10, 14)),
    "long-duration storage (> 6 h)": (0.2, 0.1, 1.5, (8, -16)),
    "EV charging (Enel X Way)": (1.6, 2.0, 2.3, (8, -16)),
    "thermal generation": (1.5, 1.0, 0.4, (8, 8))}
fig, ax = plt.subplots(figsize=(9.5, 6))
for name, (x, y0, y1, off) in XY.items():
    ax.scatter(x, y0, s=300, color=LIGHT, edgecolor=NAVY, zorder=3)
    ax.annotate("", xy=(x + .22, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color=ORANGE if y1 > y0 + .2 else GREY, lw=1.6))
    ax.annotate(name, (x, y0), xytext=off, textcoords="offset points", fontsize=8.5, color=NAVY)
ax.text(-.2, 2.55, "the gap Toyota fills:\nbatteries (stationary and on wheels)\nturned into grid services", fontsize=8.5, color=ORANGE)
ax.set(xlim=(-.3, 3.1), ylim=(-.2, 2.75), xlabel="appropriability: how much value Enel keeps →",
       ylabel="competitive position: absent · basic · differentiating →",
       title="Enel AS-IS → TO-BE: storage must move up, and Enel does not own it")
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "1_asis_tobe.png", dpi=160); plt.show()

# %% [markdown]
# **The gap.** Enel has the market (GWh of storage contracts, 10 GW of flexibility, grids, charging points, 54 million
# customers) and lacks the **technology that turns batteries, stationary or on wheels, into grid assets**, from suppliers it
# can use under the new EU rules. In the lecture's terms Enel is the client with *market, brand and distribution but lacking a
# new technology*: the profile that fits a **Visionary**.
#
# ## 2 · Choose
# ### 2.1 What each firm would bring to the gap
# For each of the ten firms, the share of its newest in-perimeter families (2020–2022) in the technologies of Enel's TO-BE
# (validated segments of Step 1), the overlap with Enel's own portfolio (absorptive capacity), its size and its country.

# %%
TOBE = {"grid services (control, V2G, BMS)": ["Grid control & energy management", "EV charging & V2G", "Battery management & state estimation"],
        "BESS (systems, safety)": ["Battery energy storage (any chemistry)", "Safety & thermal management", "Lithium-ion batteries"],
        "power conversion": ["Power conversion (PCS, inverters)"],
        "long duration (> 6 h)": ["Flow batteries", "Compressed / liquid air", "Thermal & Carnot batteries", "Pumped hydro",
                                  "Mechanical: flywheel & gravity", "Sodium & other non-lithium batteries", "Hydrogen / power-to-X"]}
newest = lp[lp.year.between(2020, 2022) & lp.entity.isin(FIRMS)]
ms = newest.merge(seg, on="docdb_family_id")
fit = pd.DataFrame({k: ms[ms.segment.isin(v)].groupby("entity").docdb_family_id.nunique() / newest.groupby("entity").docdb_family_id.nunique()
                    for k, v in TOBE.items()}).reindex(FIRMS).fillna(0) * 100

cpc = s4.cpc_long(step0)
enel_groups = set(cg_all.g[~cg_all.g.str.startswith("Y") & cg_all.g.str.match(r"^[A-H]\d{2}[A-Z]\d+$")])
enel_groups = {g for g in enel_groups if int(re.sub(r"^[A-H]\d{2}[A-Z]", "", g)) < 2000}
fg = lp[lp.year.between(2015, 2022) & lp.entity.isin(FIRMS)].merge(cpc[["docdb_family_id", "group"]], on="docdb_family_id")
ov = pd.DataFrame({
    "target overlap: firm's CPC groups where Enel files (%)": fg.groupby("entity").group.apply(lambda g: 100 * len(set(g) & enel_groups) / max(1, len(set(g)))),
    "acquirer overlap: Enel's groups where the firm files (%)": fg.groupby("entity").group.apply(lambda g: 100 * len(set(g) & enel_groups) / len(enel_groups))}).reindex(FIRMS)
CHINA = {"HUAWEI", "SUNGROW", "DALIAN RONGKE POWER"}
choose = pd.DataFrame({"name": pd.Series(NAME), "category (Step 5)": quad.category,
                       "P(category)": quad["P(own category)"], "future score": future["future score"],
                       "present score": present["present score (RRF)"]}).join(fit.round(0)).join(ov.round(0))
choose["large group (partner, not target)"] = quad["large group"]
choose["EU funding rule on high-risk inverters/PCS"] = ["applies (China)" if f in CHINA else "—" for f in choose.index]  # by firm id
assert all((choose.loc[f, "EU funding rule on high-risk inverters/PCS"] != "—") == (f in CHINA) for f in choose.index)
choose = choose.sort_values("future score", ascending=False).round(2)
choose.to_csv(OUT / "2_choose.csv")
choose

# %% [markdown]
# ### 2.2 The pick
# The rule of the lecture, applied step by step:
# 1. **Category from the gap.** Enel lacks a technology, not a market: we look first at the **Visionaries** (Toyota, Huawei,
#    Siemens) and at the Leaders (Sungrow, LG). The Challengers and Niche players (ESS Tech, Sumitomo Electric, Panasonic,
#    Rongke Power, Lotte Chemical) are strong on flow batteries and cells **filed before 2020**, and their newest filings are
#    below the average firm: buying them would buy the sector's past.
# 2. **Usable in EU-funded projects.** Since April 2026 the Commission's interim guidance makes solar and storage projects
#    that use inverters or power conversion systems (PCS) from high-risk countries, China first, ineligible for EU funding,
#    EIB loans included. The rule restricts *funding*, not partnerships: it does not forbid working with Huawei, Sungrow or
#    Rongke Power. But Huawei's and Sungrow's storage offer is built on their own PCS, so in Enel's EU-funded plants a core
#    partnership with them carries a funding risk; we keep the three as benchmarks. **The pick does not rest on this
#    filter**: on fit with Enel's gap Toyota is ahead of Huawei too (point 3 and §3.1).
# 3. **Fit with the gap.** Among the remaining Visionaries and Leaders, **Toyota (with PPES)** has the largest share of
#    newest families in grid services (83%: control, V2G, battery management; Huawei 51%, Siemens 29%) and also files on
#    battery systems (57%); read one by one, 24 of its 42 newest families use vehicle batteries as grid resources (§3.1);
#    Siemens is spread over hydrogen, thermal storage and wind-plant control. LG's newest filings cover battery storage
#    systems (88%) and power conversion (65%) even better, and it is second in the future score; but they are only 17,
#    falling (a fifth of the sector's growth), and its category is open (Leader 53%, Visionary 46%). The real question is
#    **what Enel needs a partner for**. To *buy* BESS hardware, LG is the natural supplier, one of several non-Chinese
#    makers: a generic input (lecture: *buy it from the market*), a procurement decision. To *co-develop* the use of vehicle
#    batteries, new and second-life, as grid resources, which no one sells off the shelf, Toyota is the only one of the ten
#    with a portfolio there. That gap needs an alliance; the hardware does not.
# 4. **Robustness.** Toyota is first in the future score under every variant of Step 4, a Visionary in 89% of the draws and
#    in all twelve combinations of Step 5; 48% of its newest families did become highly cited by 2025 (sector: 16%).
#
# **The pick: Toyota Motor with its battery affiliates — a large Visionary.** In our data the Toyota group includes Prime
# Planet Energy & Solutions (PPES, Toyota 51% / Panasonic 49%) and Toyota Battery (formerly Primearth EV Energy, wholly
# owned since 2024); the pilot's counterparty would be Toyota Motor (Toyota Motor Europe), with the affiliate that owns
# the relevant inventions.
#
# ## 3 · Explain: why is Toyota strong?
# ### 3.1 Its core competences, from its patents
# Revealed technological advantage (RTA, Patel & Pavitt 1997): the firm's share of the perimeter's families in a segment
# divided by its share of all perimeter families (2015–2022); above 1 = specialised.

# %%
p15 = lp[lp.year.between(2015, 2022)]
m15 = p15.merge(seg, on="docdb_family_id")
tot_seg = m15.groupby("segment").docdb_family_id.nunique(); tot = p15.docdb_family_id.nunique()
def rta(e):
    s = m15[m15.entity == e].groupby("segment").docdb_family_id.nunique()
    n = p15[p15.entity == e].docdb_family_id.nunique()
    return (s / n) / (tot_seg / tot)
RTA = pd.DataFrame({NAME[f]: rta(f) for f in ["TOYOTA MOTOR", "LG", "SIEMENS", "ESS TECH"]}).fillna(0)
RTA["sector families 2015-22"] = tot_seg
RTA = RTA.sort_values("Toyota (with PPES)", ascending=False)
RTA.round(2).to_csv(OUT / "3_rta.csv")
RTA.round(2)

# %%
tg = newest[newest.entity == "TOYOTA MOTOR"].merge(cpc[["docdb_family_id", "group", "subclass"]], on="docdb_family_id")
titles = json.load(open("../common/cpc_subclass_titles_2026_08.json"))
top_groups = tg.groupby(["group", "subclass"]).docdb_family_id.nunique().sort_values(ascending=False).head(10).reset_index()
top_groups["subclass title"] = top_groups.subclass.map(lambda s: titles.get(s, "")[:70])
top_groups["Enel also files here"] = top_groups.group.isin(enel_groups)
top_groups.rename(columns={"docdb_family_id": "Toyota newest families"}).to_csv(OUT / "3_toyota_top_groups.csv", index=False)
top_groups.rename(columns={"docdb_family_id": "Toyota newest families"})

# %% [markdown]
# **Reading.** Toyota's newest in-perimeter families are about **managing electricity across many batteries**: supply–demand
# adjustment, aggregation servers, smart-grid information processing, charge/discharge control of vehicles connected to the
# grid, battery management (CPC H02J 3, H02J 7, H02J 13, B60L 53/55/58, G06Q 50). Its RTA in **EV charging & V2G** is 7.6,
# against at most 0.6 for the other nine firms; it is also specialised in battery storage (1.4) and at the sector average
# in grid control (1.0). All ten of its most used CPC groups are groups where Enel also files (absorptive capacity). Its battery affiliates and its stationary *Sweep* system,
# which reuses vehicle batteries of mixed chemistries on the grid (with JERA since 2022, with Mazda since 2025, with TEPCO
# on a wind farm), give it the hardware side.
#
# ### 3.1b A closer look: Toyota's 42 newest families, and V2G in the strict sense
# Two checks before resting the recommendation on Toyota (review of our pitch). (1) The segment *EV charging & V2G* also
# contains one-way charging: is Toyota's specialisation really about the grid? (2) The "grid services" share pools three
# segments: what are the 42 families actually about? We read each family's title and abstract and put it in one category
# (`inputs/toyota_2020_22_reading.csv`, family IDs only), and we recomputed the RTA on a **strict V2G** subset: families of
# the EV segment whose title or abstract names vehicle-to-grid/home, bidirectional power, a virtual power plant, demand
# response, or discharging/exchanging power with the grid.

# %%
reading = pd.read_csv("inputs/toyota_2020_22_reading.csv")
t42 = set(newest.loc[newest.entity == "TOYOTA MOTOR", "docdb_family_id"])
assert set(reading.docdb_family_id) == t42, "the reading must cover exactly Toyota's newest in-perimeter families"
read_tab = reading["category (read from title and abstract)"].value_counts().rename("families").to_frame()
read_tab["share (%)"] = (100 * read_tab.families / len(reading)).round(0)
read_tab.to_csv(OUT / "3_toyota_42_reading.csv")
txt = (step0.drop_duplicates("docdb_family_id").set_index("docdb_family_id")[["appln_title", "appln_abstract"]]
       .fillna("").agg(" ".join, axis=1).str.lower())
STRICT_V2G = (r"vehicle[- ]to[- ](grid|home|building)|\bv2[ghbx]\b|bidirectional|bi-directional|virtual power plant|\bvpp\b|"
              r"demand response|discharg\w*[^.]{0,80}(grid|network|power system|distribution)|"
              r"(supply|feed)\w*[^.]{0,40}(to|into) the (power )?(grid|network)|exchang\w* (of )?(electric )?power")
ev = set(seg.loc[seg.segment == "EV charging & V2G", "docdb_family_id"])
strict = {f for f in ev if f in txt.index and re.search(STRICT_V2G, txt[f])}
n_all = p15.docdb_family_id.nunique(); n_ev = p15.docdb_family_id[p15.docdb_family_id.isin(ev)].nunique()
n_st = p15.docdb_family_id[p15.docdb_family_id.isin(strict)].nunique()
v2g_tab = pd.DataFrame({NAME[f]: {"families 2015-22": p15[p15.entity == f].docdb_family_id.nunique(),
                                  "EV charging & V2G": p15[(p15.entity == f) & p15.docdb_family_id.isin(ev)].docdb_family_id.nunique(),
                                  "strict V2G": p15[(p15.entity == f) & p15.docdb_family_id.isin(strict)].docdb_family_id.nunique()}
                        for f in FIRMS}).T
v2g_tab["RTA, EV charging & V2G"] = (v2g_tab["EV charging & V2G"] / v2g_tab["families 2015-22"]) / (n_ev / n_all)
v2g_tab["RTA, strict V2G"] = (v2g_tab["strict V2G"] / v2g_tab["families 2015-22"]) / (n_st / n_all)
v2g_tab = v2g_tab.sort_values("RTA, strict V2G", ascending=False).round(2)
v2g_tab.to_csv(OUT / "3_v2g_strict_rta.csv")
print(f"strict V2G: {n_st} of the {n_ev} perimeter families of the EV segment, 2015-22")
display(read_tab); v2g_tab

# %% [markdown]
# **Reading.** Read one by one, Toyota's 42 newest families are: **24 (57%) about vehicle batteries used as grid resources**
# (charging *and discharging* control of fleets, vehicle-to-home, virtual power plants, demand response, settlement of the
# energy exchanged with the grid), **10 (24%) about grid and microgrid energy management** without a vehicle in the
# abstract, **7 (17%) stationary storage** (5 redox-flow batteries; 2 battery cabinets that charge and discharge on the
# grid's demand-response requests) and 1 cell module. So 34 of 42 (81%) are about operating batteries for the grid; one-way
# charging is not what drives the specialisation. On the **strict V2G** subset Toyota's RTA rises to **13.2** (16 of its 62
# families of 2015–2022), against 0.5 for Siemens and 0 for the eight others. *Second life* does not appear in these
# abstracts: Toyota's evidence there is its deployed *Sweep* systems (JERA, 485 kW / 1,260 kWh, grid-connected since
# October 2022, built from reclaimed hybrid and electric-vehicle batteries of mixed chemistries), not its recent patents.
# The pilot should therefore lead with V2G and aggregation, where the patents are, and test second life as a second step.

# %% [markdown]
# ### 3.2 VRIO with patent evidence (Step 6 lecture)

# %%
def firm_stats(e):
    fams = p15[p15.entity == e].docdb_family_id.unique()
    nf = newest[newest.entity == e].docdb_family_id.unique()
    allf = links[links.entity == e]
    f = feat.reindex(nf)
    return {"newest in-perimeter families 2020-22": len(nf),
            "sector families per year 2015-22 (all)": round(allf[allf.year.between(2015, 2022)].docdb_family_id.nunique() / 8, 1),
            "inventors per newest family (mean)": round(f.n_inventors.mean(), 1),
            "CPC subclasses covered 2015-22": cpc[cpc.docdb_family_id.isin(fams)].subclass.nunique(),
            "segments covered 2015-22": m15[m15.entity == e].segment.nunique(),
            "first family in the sector (experience)": int(allf.year.min()),
            "newest families with a new CPC pair (%)": round(100 * f.new_pair.mean(), 0),
            "newest families filed in >= 2 offices or PCT (%)": round(100 * ((f.family_size_pub >= 2) | (f.pct_pub > 0)).mean(), 0),
            "originality of newest families (mean)": round(f.originality.mean(), 2),
            "present rank (Step 3)": int(present["present score (RRF)"].rank(ascending=False)[e]),
            "future rank (Step 4)": int(future["future score"].rank(ascending=False)[e])}
prof = pd.DataFrame({NAME[f]: firm_stats(f) for f in ["TOYOTA MOTOR", "LG", "SIEMENS", "ESS TECH"]})
prof.to_csv(OUT / "3_scope_size_experience.csv")
prof

# %%
v2g = m15[m15.segment.isin(["EV charging & V2G", "Grid control & energy management"]) & m15.year.between(2020, 2022)]
rta_v2g = pd.Series({NAME[f]: rta(f).get("EV charging & V2G", 0) for f in FIRMS}).sort_values(ascending=False)
print("RTA in EV charging & V2G, ten firms:", rta_v2g.round(1).to_dict())
VRIO = pd.DataFrame([
    ["Value", "does it create economic value?",
     f"future score {future.loc['TOYOTA MOTOR', 'future score']:.0f}% (mean probability that a newest family becomes highly cited; 1st of 10 under every variant and in every bootstrap draw); 48% of its newest families became highly cited by 2025 vs 16% in the sector", "yes"],
    ["Rarity", "do few competitors have it?",
     f"RTA {rta_v2g.iloc[0]:.1f} in EV charging & V2G, the highest of the ten (next: {rta_v2g.index[1]} {rta_v2g.iloc[1]:.1f}); {v2g_tab.iloc[0]['RTA, strict V2G']:.1f} on strict V2G (others at most {v2g_tab.iloc[1:]['RTA, strict V2G'].max():.1f}); RTA {RTA.loc['Battery energy storage (any chemistry)', 'Toyota (with PPES)']:.1f} in battery storage; among the ten, only Toyota joins vehicle batteries and grid management; the sector's grid-control filings come mostly from Chinese grid companies, which are not suppliers", "yes"],
    ["Imitability", "is it costly to imitate?",
     f"{prof.loc['newest families filed in >= 2 offices or PCT (%)', 'Toyota (with PPES)']:.0f}% of newest families protected in >= 2 offices at publication; originality {prof.loc['originality of newest families (mean)', 'Toyota (with PPES)']}, highest of the ten; filing in the sector since {prof.loc['first family in the sector (experience)', 'Toyota (with PPES)']}; the know-how needs a vehicle fleet and a battery maker (PPES)", "yes"],
    ["Organization", "can it exploit it? (qualitative)",
     "Sweep storage systems with JERA, TEPCO and Mazda; V2G pilots with US utilities (Oncor, SDG&E, Pepco); Toyota Motor Europe energy partnerships (British Gas, The Mobility House) with demand response from 2026 and V2G next; an existing charging partnership with Enel X Way in Italy", "yes, but outside Japan only through partners"]],
    columns=["VRIO", "question", "evidence", "verdict"])
VRIO.to_csv(OUT / "3_vrio_toyota.csv", index=False)
VRIO

# %% [markdown]
# **Reading.** Yes to all four, with one nuance: Toyota organises the competence through utility partners outside Japan.
# That is the opening for Enel. **Scope**: many CPC subclasses and segments, from batteries to grid management. **Size**: a
# global group (too large to buy, lecture: *small firms can be bought, large ones only partnered*). **Experience**: in the
# sector for decades. **Ambidexterity**: present rank 6, future rank 1: it is exploring now, from a modest base.
#
# ## 4 · Recommend
# ### 4.1 Which move?
# The lecture's decision table: core → make or buy; **non-core but specialised → ally** (alliance, co-development, joint
# venture); non-core generic → buy from the market.
# - For Enel, aggregating batteries into grid services is **core** (it is the business of Enel X and of its storage fleet);
#   the vehicle-battery and battery-management technology behind it is **non-core but specialised** (Enel does not build cars
#   or cells, and cannot buy it off the shelf). → **Ally.**
# - Toyota is a **large Visionary**: too big to buy (tutorial 50: *a large Visionary, like a Challenger, is a partner*).
# - **Overlap** (integration paradox): 56% of Toyota's CPC groups (2015–2022) are groups where Enel also files, the highest
#   share after Huawei's (58%) and far above LG's (30%): Enel can absorb what Toyota brings. Toyota covers only 10% of Enel's
#   own groups: little duplication of what Enel already does. In the lecture's matrix this is *high absorptive capacity, low
#   conflict*, and an alliance avoids the integration conflicts of a merger.
# - **Time and speed**: Toyota Motor Europe plans V2G in Europe after demand-response services in 2026 and wants more energy
#   partners in more countries; Enel's MACSE plants enter service in 2028–2029. Speed matters more than full control.
#
# **Recommendation.** *Enel should **ally with** Toyota Motor (with PPES), a **Visionary**, through a **co-development
# alliance** that turns Toyota's vehicle batteries, first in use and then second-life, into grid resources managed by Enel,
# starting with a pilot and with an option for a joint venture. LG remains Enel's candidate supplier of BESS hardware.*
#
# ### 4.2 Three arguments, each backed by a chart

# %%
fig, axs = plt.subplots(1, 3, figsize=(18, 5.6))
# 1 · why this company: the quadrant
q = quad.copy()
xm, ym = q.future.median(), q.present.median()
for f, r in q.iterrows():
    is_t = f == "TOYOTA MOTOR"
    axs[0].scatter(r.future, r.present, s=r["families 2015-22"] * 5, color=ORANGE if is_t else LIGHT, edgecolor=NAVY if not is_t else ORANGE, zorder=3)
    axs[0].annotate(r["name"], (r.future, r.present), xytext=(5, 5), textcoords="offset points", fontsize=8.5,
                    color=ORANGE if is_t else NAVY, weight="bold" if is_t else "normal")
axs[0].axvline(xm, color=GREY, lw=.8); axs[0].axhline(ym, color=GREY, lw=.8)
x0, x1 = axs[0].get_xlim(); y0, y1 = axs[0].get_ylim()
for t, xx, yy, ha, va in [("CHALLENGERS", x0, y1, "left", "top"), ("LEADERS", x1, y1, "right", "top"),
                          ("NICHE", x0, y0, "left", "bottom"), ("VISIONARIES", x1, y0, "right", "bottom")]:
    axs[0].text(xx, yy, t, ha=ha, va=va, fontsize=8, color=MID, weight="bold")
axs[0].set(xlabel="future score (Step 4)", ylabel="present score (Step 3)", title="1 · Why Toyota: the strongest vision on the quadrant")
# 2 · why it fits: share of newest families in Enel's TO-BE technologies
fz = fit.rename(index=NAME).loc[["Toyota (with PPES)", "LG", "Siemens", "ESS Tech", "Huawei", "Sungrow"]]
fz.plot.barh(ax=axs[1], stacked=False, color=[ORANGE, NAVY, BLUE, GREEN], width=.8)
axs[1].invert_yaxis(); axs[1].set_ylabel("")
axs[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
axs[1].set(xlabel="share of newest in-perimeter families 2020–22 (%)", title="2 · Why it fits: what its new filings cover")
# 3 · why this form: overlap and size
for f, r in choose.iterrows():
    is_t = f == "TOYOTA MOTOR"
    axs[2].scatter(r["target overlap: firm's CPC groups where Enel files (%)"], r["future score"], s=90,
                   color=ORANGE if is_t else (MID if r["EU funding rule on high-risk inverters/PCS"] != "—" else NAVY), zorder=3,
                   marker="o" if r["large group (partner, not target)"] else "s")
    axs[2].annotate(r["name"], (r["target overlap: firm's CPC groups where Enel files (%)"], r["future score"]), xytext=(5, 4),
                    textcoords="offset points", fontsize=8.5, color=ORANGE if is_t else NAVY)
axs[2].set(xlabel="firm's CPC groups where Enel also files (%): absorptive capacity", ylabel="future score",
           title="3 · Why an alliance: close to Enel, too large to buy")
axs[2].text(.01, .01, "circles: large groups · squares: buyable · grey: EU high-risk supplier rule", transform=axs[2].transAxes, fontsize=8, color=GREY)
fig.tight_layout(); fig.savefig(OUT / "4_three_arguments.png", dpi=160); plt.show()

# %% [markdown]
# **Argument 1 — Why this company?** The strongest and most robust vision of the quadrant (future score 1st under every
# variant, Visionary in 89% of the draws), with a VRIO profile that passes all four tests (§3.2).
#
# **Argument 2 — Why does it fit Enel?** Its new filings are on what Enel needs to become: grid services from batteries
# (control, V2G, battery management) and battery systems, from a non-Chinese supplier usable under the EU rules; it fills the
# gap of the AS-IS → TO-BE map (storage technology that Enel does not own) without duplicating what Enel already does well.
#
# **Argument 3 — Why an alliance?** Toyota is too large to buy; the competence is specialised but not Enel's core; the
# overlap with Enel's own CPC groups gives absorptive capacity; speed matters (MACSE plants from 2028, Toyota's European V2G
# roll-out). And Enel X Way and Toyota already have a charging partnership in Italy to build on.
#
# ### 4.3 How, in time
# | when | step | Enel brings | Toyota brings |
# |---|---|---|---|
# | 2027 | **V2G and demand-response pilot** in Italy and Spain, extending the Enel X Way charging partnership | charging points, flexibility platform (10 GW), access to the balancing markets | vehicles, bidirectional charging, power-management IP |
# | 2028 | **second-life storage** (Sweep) at one Enel BESS or MACSE site | site, grid connection, operation, revenue stacking | second-life packs from its European fleet, Sweep control |
# | 2029 | **go / no-go on a joint venture** for vehicle-to-grid services and second-life storage plants in Europe | project pipeline and offtake | battery supply and technology |
#
# **Criteria fixed before the pilot** (the 2029 decision is only as good as what the pilot measures):
# - *V2G:* power actually available in the contracted hours (share of the committed MW delivered when called); share of
#   drivers whose departure charge target was met; battery degradation cost per MWh delivered to the grid;
# - *second life:* cost per usable kWh against a new lithium BESS of the same duration; availability of the plant; volume
#   of retired packs Toyota can commit in Italy and Spain per year;
# - *go* if the V2G service is deliverable and paid at a margin and second-life cost per usable kWh is competitive;
#   otherwise keep only the V2G service contract, or walk away.
#
# Governance (lecture: *contracts are incomplete*): a joint steering committee; IP rules agreed upfront (background stays
# with its owner; foreground on the grid side to Enel, on the vehicle and battery side to Toyota; licences to each other);
# exclusivity limited to Italy and Spain and to a fixed period.
#
# ### 4.4 Two risks
# 1. **Freedom to operate and IP leakage.** Vehicle–grid integration is crowded with Chinese grid companies' and car makers'
#    patents (State Grid alone holds 17% of the sector's families): a freedom-to-operate search on the pilot's design before
#    2027, and the IP rules above, so that neither side's background knowledge leaks into the other's products.
# 2. **Dependency and scale.** Toyota sells fewer battery-electric cars than its rivals in Europe, and second-life volumes
#    grow only as its fleet ages; a pilot of a few MW is small next to Enel's GWh of lithium BESS. The alliance is therefore
#    a **complement** to Enel's BESS procurement, not a substitute, with a walk-away point at the 2029 review.
#
# **Alternatives considered.** *LG* (Leader or Visionary, uncertain): a supply partner for the MACSE plants (energy storage
# systems from a non-Chinese maker), a procurement decision rather than a technology alliance. *ESS Tech* (Challenger, the
# only buyable firm with a strong present): its newest filings are below the average and it is moving capital from iron-flow
# to sodium-ion batteries (June 2026); at most a small minority stake as an option on long-duration storage. *Siemens*
# (Visionary in 68% of draws): a partner for hybrid plants (wind, hydrogen, thermal storage) rather than for batteries.
# *Huawei* (Visionary, third in the future score): strong in power conversion, weaker than Toyota on grid services (51% vs
# 83%) and absent from V2G; and its PCS-based offer falls under the EU funding rule on high-risk inverters. *Sungrow,
# Rongke Power*: benchmarks, for the same funding reason.
#
# ## 5 · Closing the loop: Enel's three questions

# %%
fam_all, _ = S.family_table(apps, step0[["docdb_family_id", "cpc_codes"]])
fam_all = fam_all.set_index("docdb_family_id")
c = cpc.drop_duplicates(["docdb_family_id", "group"]).assign(year=lambda d: d.docdb_family_id.map(fam_all.priority_year))
n = c.groupby(["group", "year"]).size().unstack(fill_value=0)
rec, old = n.reindex(columns=range(2020, 2023), fill_value=0).sum(axis=1), n.reindex(columns=range(2016, 2019), fill_value=0).sum(axis=1)
yrs = fam_all.priority_year
sector_ratio = yrs.between(2020, 2022).sum() / yrs.between(2016, 2018).sum()
hot = pd.DataFrame({"families 2016-18": old, "families 2020-22": rec,
                    "growth relative to the sector": ((rec + 1) / (old + 1)) / sector_ratio})
hot = hot[hot["families 2020-22"] >= 50].sort_values("growth relative to the sector", ascending=False).head(12)
hot["subclass title"] = hot.index.str[:4].map(lambda s: titles.get(s, "")[:60])
LABEL = {"G06F17": "data processing, models", "G06F30": "simulation and design of storage plants", "G06N3": "neural networks (AI)",
         "A62C37": "fire suppression (battery rooms)", "A62C3": "fire prevention (battery systems)", "G06Q30": "energy trading, markets",
         "G06Q10": "operation planning, scheduling", "G06Q50": "ICT for utilities", "F01K11": "steam accumulators (thermal storage)",
         "F01K17": "heat storage in power plants", "H02B1": "substations, switchgear", "F04B39": "compressors (compressed air)"}
hot.insert(0, "what it is", hot.index.map(lambda g: LABEL.get(g, "")))
hot.to_csv(OUT / "5_hot_groups_2020_22.csv")
hot.round(1)

# %% [markdown]
# | Enel's question | Answer | Steps |
# |---|---|---|
# | **1. How is the sector doing?** | Growing fast: 18.8% a year since 2010 (all patents: 6.1%), from 6 to 28 families per 10,000; driven by China (80% of applicants); unconcentrated (HHI 0.025) but with State Grid holding 17% of the families. | 1–2 |
# | **2. Which segments grow, which fade?** | Growing: grid control and energy management (+194%, now 46% of the field), safety and thermal management, hydrogen, compressed air, gravity, pumped and thermal storage (long duration); the CPC groups growing fastest in 2020–22 are the digital operation of storage (simulation, AI, scheduling and trading), fire suppression for battery systems, heat storage in power plants and compressors for compressed air (table above). Fading: flow batteries (+22% only), sodium and other non-lithium chemistries, supercapacitors. The firms leading flow batteries today (ESS Tech, Sumitomo Electric, Rongke Power) have the weakest newest filings. | 1–2, 4 |
# | **3. Whom to buy or partner with?** | **Ally with Toyota (with PPES)**, the strongest Visionary, through a co-development alliance on grid storage from vehicle and second-life batteries, with a joint-venture option in 2029. Keep LG as a non-Chinese BESS supplier; watch ESS Tech as an option on long duration. | 3–6 |
#
# ### Sources (market and regulation)
# - Enel, *BESS: a more flexible grid* (June 2025); ESS News, *Enel plans 2.3 GW of battery energy storage through 2027* (Nov 2024).
# - Energy-Storage.news, *Italy's first MACSE auction* (Oct 2025) and *second MACSE auction* (Nov 2026); pv magazine, *Italy awards 16 GWh of battery storage in second auction* (25 Nov 2026); Modo Energy, *Enel leads 16 GWh MACSE* (Nov 2026).
# - Enel X, *Flessibilità*, Elettricità Futura conference (8 July 2026): 10+ GW of flexibility, 110+ programmes; Enel X Way: 60,000 public charging points in Europe.
# - pv magazine / ESS News, *EU funding ban on high-risk inverters extends to BESS* (4 May 2026); S&P Global, *EU PV, storage inverter funding ban* (Aug 2026).
# - Toyota: Sweep Energy Storage System with JERA (2022), with Mazda (Aug 2025), second-life BESS with TEPCO; Toyota Motor Europe energy partnerships (Nov 2025); Toyota–Oncor V2G pilot (Dec 2025); Fortune Italia, *Enel X Way e Toyota partner* .
# - ESS Tech, press release of 23 June 2026 (capital reallocated to sodium-ion) and Q2 2026 results.

# %%
summary = {"pick": "Toyota Motor (with battery affiliates PPES and Toyota Battery)", "category": "Visionary (large group)", "move": "co-development alliance, JV option 2029",
           "fit_newest_shares_pct": fit.loc["TOYOTA MOTOR"].round(0).to_dict(),
           "overlap_pct": ov.loc["TOYOTA MOTOR"].round(0).to_dict(),
           "enel_families": int(len(client)), "enel_in_sector": int(in_sector)}
json.dump(summary, open(OUT / "step6_summary.json", "w"), indent=1)
summary
