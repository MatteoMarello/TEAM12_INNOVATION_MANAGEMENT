"""Overview figure of the landing README (docs/img/overview.png), built only from the published outputs of Steps 1-3.
Run from the repository root:  python docs/img/make_overview.py"""
from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"
NAVY, ORANGE, GREEN, GREY, LIGHTBLUE, SILVER = "#002B49", "#EF7B00", "#408C75", "#4A5A6A", "#4F7CA3", "#B9C1C1"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "font.size": 10})

fam = pd.read_csv(A / "step1/outputs/2_2_families_per_year.csv", index_col=0).loc[2010:2023]
seg = pd.read_csv(A / "step1/outputs/3_4_segment_growth.csv", index_col=0).sort_values("growth_pct")
sc = pd.read_csv(A / "step3/outputs/step3_present_score.csv", index_col=0).sort_values("present score (RRF)")
sector_growth = 100 * (fam.loc[2020:2023, "sector"].sum() / fam.loc[2016:2019, "sector"].sum() - 1)

fig, ax = plt.subplots(1, 3, figsize=(21, 6), gridspec_kw={"width_ratios": [1, 1.1, 1.05], "wspace": 0.95})
idx = fam / fam.loc[2010] * 100
for col, c, lab in [("sector", NAVY, "Storage sector"), ("Y02E", GREEN, "Y02E (climate tech, energy)"), ("all PATSTAT", GREY, "All PATSTAT")]:
    ax[0].plot(idx.index, idx[col], marker="o", ms=3, lw=2.5 if col == "sector" else 1.8, color=c, label=lab)
    ax[0].text(2023.3, idx[col].iloc[-1], f"×{idx[col].iloc[-1] / 100:.1f}", color=c, fontweight="bold", va="center")
ax[0].set(title="1 · A fast-growing field", ylabel="families per priority year (2010 = 100)", xlim=(2009.5, 2024.5)); ax[0].legend(frameon=False, loc="upper left"); ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))

colors = [ORANGE if g > sector_growth else SILVER for g in seg.growth_pct]
ax[1].barh(seg.index, seg.growth_pct, color=colors)
for y, g in enumerate(seg.growth_pct): ax[1].text(g + 3, y, f"+{g:.0f}%", va="center", fontsize=9, color=GREY)
ax[1].axvline(sector_growth, color=NAVY, ls="--", lw=1); ax[1].text(sector_growth + 4, -0.6, f"whole sector +{sector_growth:.0f}%", color=NAVY, fontsize=9)
ax[1].set(title="2 · Which segments grow (2016–19 → 2020–23)", xlabel="growth in families (%)")

labels = [f"{n} ({c})" + ("  ↑" if r == "rising" else "") for n, c, r in zip(sc.name, sc.country, sc.role)]
ax[2].barh(labels, sc["present score (RRF)"], color=[LIGHTBLUE if c == "CN" else NAVY for c in sc.country])
for y, (v, p) in enumerate(zip(sc["present score (RRF)"], sc["weights around ours: P(top 3)"])):
    ax[2].text(v + 0.5, y, f"{v:.0f} · P(top 3) {p:.0%}", va="center", fontsize=9, color=GREY)
ax[2].set(title="3 · Present value of the 10 scored firms", xlabel="present score (RRF, 2015–19 portfolio)", xlim=(50, 100))
fig.suptitle("Utility-scale electricity storage · PATSTAT PROD · 57,283 patent families · client: Enel", x=0.01, ha="left", color=GREY, fontsize=13)
fig.savefig(ROOT / "docs/img/overview.png", dpi=130, bbox_inches="tight")
print("saved docs/img/overview.png")
