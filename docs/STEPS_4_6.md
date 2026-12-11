# Steps 4–6 · Future value, Magic Quadrant, recommendation

Team 12 · utility-scale electricity storage · client **Enel**. Every choice below follows the course material (kick-off
slides, lecture *Predicting future value* of 23 Nov, Step 6 lecture *Matching the client's needs* of 7 Dec, TIP tutorial 5
`50_predicting_future_value`, the papers posted on 4 Dec) and is tested where a test is possible. Notebooks:
[`analysis/step4`](../analysis/step4), [`analysis/step5`](../analysis/step5), [`analysis/step6`](../analysis/step6).

## Data added for Steps 4–6 (PATSTAT PROD on TIP)

| Extraction | Content | Use |
|---|---|---|
| [`tip/02_tip_extract_s4.py`](../analysis/tip/02_tip_extract_s4.py) | for the 57,283 Step-0 families: application dates and teams (TLS201), 601,675 citations made by their publications with date, origin and category (TLS211/212/215), the cited publications with family and CPC/IPC subclasses (TLS224/209), 53,920 cited non-patent documents (type, DOI, year; no text) | ingredients at publication |
| [`tip/03_tip_extract_client.py`](../analysis/tip/03_tip_extract_client.py) | Enel group and Endesa families (255; ENEL-PC, an unrelated Polish firm, excluded) with CPC groups | client portfolio (Step 6) |

TIP runs PATSTAT on BigQuery; the scripts are run in a TIP terminal from a clone of this repository. Exports stay private.

## Step 4 · Future score

| Choice | Course reference | Why | Test |
|---|---|---|---|
| Patent perspective: family-level predictions, then firms | tutorial 50 (also company and CPC perspectives allowed) | firms of very different sizes; a firm-level model would have ~60 observations | §8 back-test at firm level |
| Roles of years: history ≤2007, train 2008–15, test 2016–19, newest 2020–22, latest 2023–24 | tutorial 50 (2000–2022, 3-year target) | the newest years' 3-year window closed in 2025: a last check is possible | §5 last check |
| Ingredients only at the **first publication** | tutorial 50 section 4 (*leakage*) | the newest filings have nothing else | — |
| Citations at publication: published within 12 months of the first publication, EXA/OPP dropped | tutorial keeps the search phase (EP sample) | measured lags: CN/PCT/KR citations sit on the first publication (median 0 days), US on grants (2.4 years), EP search reports ~0.5 years | coverage by year: 0.74–0.85 for test/newest, ~0.45 for 2023–24 → those years only as robustness |
| Backward citations per **cited family** | tutorial counts publications | the same prior art is cited by several members | — |
| Team = largest team of one application | tutorial counts persons over the EP family | the same inventor has a different person_id in each office | — |
| New CPC pairs and hot subfields on the **whole sector since the 1900s**; **Y tags excluded** | lecture: compute first years on a large reference set; tutorial excludes indexing codes | two thirds of the families carry Y02E: every pair with it would look new | — |
| Text novelty for all 57k families, **backward IDF** | kick-off: Kelly et al. 2021; tutorial shows examples only | forward similarity would need the future | runs in 40 s |
| Target: top 20% of 3-year citations within **priority year × first office** | tutorial: within priority year | year-only: highly cited 22% CN, 30% US, 4–8% JP/KR/Europe-first; ours: 14–20% everywhere | tutorial target as robustness (ρ 0.89) |
| Four models with fixed defaults (logit, SVM, random forest, XGBoost) | tutorial 6.5 | no tuning on test years | SHAP (Lundberg & Lee 2017) |
| Baselines: each ingredient alone, chance; patent count at firm level | kick-off: *beat the baselines* | — | bootstrap CI of the AP gain |
| **Rolling back-test**: time frozen 5 times (2014–2018), 35–58 firms each, only data public at each freeze (checked in `8_backtest_observability.csv`), three outcomes, permutation null | kick-off: *freeze time at T… compare with baselines* | one freeze (23 firms, first version) was too noisy: a random score reached ρ 0.30 | — |
| Score handed to Step 5 chosen by a rule fixed in advance (best mean ρ on the two quality outcomes, among candidates) | tutorial: choose rule-based or prediction-based and say why | — | rule vs model on the ten firms: ρ 0.93 |
| Rule-based weights for Enel (growth .20, hot subfields .20, new recombination .15, text novelty .15, originality .10, science .10, reach .10) | tutorial section 5 (*argue the weights*) | Enel needs where storage is going, from firms that move and protect abroad | Monte Carlo weights: Toyota top 3 in 97–100% |

**Results.**
- Patent level: logistic regression AP **0.248** on 2016–19 (best single ingredient 0.199, chance 0.170; gain CI [0.034, 0.063]); on the newest 2020–22 families AP 0.235–0.255 vs 0.16. Ingredients that raise the odds: family size at publication, team, science, recent prior art, breadth.
- Firm level: predicted vs actual share of highly cited newest families ρ 0.78 (ten firms), 0.30 (63 companies).
- Back-test (v1.0, tightened to publication dates after an external review): model mean ρ 0.22 [0.06, 0.36] with later quality and 0.43 [0.33, 0.51] with 5-year citations, chosen by the rule fixed in advance; rule-based recipe 0.17 and 0.22; patent count −0.05 and 0.15; chance 95th percentile 0.15 and 0.10. The firm's past highly cited share (a baseline) is better on 5-year citations (0.63) but not on later quality (0.19): track record and newest filings carry different information, hence two axes.
- Future score (mean probability that a newest family becomes highly cited; sector 16%): Toyota 28%, LG 22%, Huawei 18%, Siemens 16%, Sungrow 15%, ESS Tech 15%, Lotte 13%, Rongke 13%, Panasonic 13%, Sumitomo Electric 11%. Toyota first in every bootstrap draw and every variant; rule-based recipe as a variant (Toyota 173, first; second without the hot-subfields indicator, `6_rule_leave_one_out.csv`). Present vs future ρ −0.19.

**Limits.** Citations are technological impact, not profit; 35–58 firms per freeze give wide intervals; LG (17 newest families) and Lotte (5) are uncertain; the perimeter is a safe, not a complete, filter.

## Step 5 · Magic Quadrant

| Choice | Course reference | Test |
|---|---|---|
| y = present score (Step 3), x = future score (Step 4), median lines, client not on the quadrant | kick-off Step 5; tutorial 50 sections 3 and 8 | — |
| Bubble size = in-perimeter families 2015–22 | kick-off (illustrative) | — |
| Large groups = partners; small/mid Visionary = acquisition target | tutorial 50 (`LARGE`) | — |
| Category probabilities from joint draws (present weights × future bootstrap) | our addition | 5,000 draws |
| 12 combinations of alternative present and future scores | our addition | category stability |

**Result.** Leaders: Sungrow, LG. Challengers: ESS Tech, Sumitomo Electric, Panasonic. Visionaries: Toyota, Huawei, Siemens. Niche players: Rongke Power, Lotte Chemical. Toyota is a Visionary in 89% of the draws and in 12/12 combinations; LG (Leader 49%, Visionary 42%) and Siemens (57%) are near the lines. No small Visionary.

## Step 6 · Recommendation

**Enel should ally with Toyota Motor (with its battery affiliates PPES and Toyota Battery), a Visionary, through a co-development alliance that turns Toyota's
vehicle and second-life batteries into grid storage managed by Enel, with a joint-venture option in 2029.**

| Lecture step | Evidence |
|---|---|
| AS-IS → TO-BE | Enel's 255 families: grid control 48%, digital 36%, PV 21%, EV charging 13% (2015–24); only 4 in the sector. TO-BE: GW-scale and longer-duration storage (MACSE: 5.7–8 h projects), flexibility (10+ GW), EU rule on high-risk PCS suppliers |
| Category from the gap | Enel has the market, lacks the technology → Visionary; all Visionaries are large → partner |
| Choose | Visionaries/Leaders; EU funding rule on high-risk inverters/PCS is a funding risk for Huawei, Sungrow, Rongke (not a ban on partnering; Toyota leads Huawei on fit anyway); Toyota: 83% of newest families on grid services, 57% on battery systems; LG's BESS/PCS is generic supply (buy from the market) |
| VRIO | V: future 1st, 48% of newest families highly cited (sector 16%) · R: RTA 7.6 in EV charging & V2G (others ≤ 0.6), 13.2 on strict V2G (others ≤ 0.5); 24 of 42 newest families use vehicle batteries as grid resources (read one by one) · I: 83% filed in ≥ 2 offices at publication, originality 0.74 (highest), in the sector since 1997 · O: Sweep systems with JERA, TEPCO, Mazda; V2G pilots with US utilities; European energy partnerships; existing Enel X Way charging partnership |
| Scope, size, experience, ambidexterity | 14 CPC subclasses, 9 segments; ~16 sector families a year; since 1997; present rank 6 → future rank 1 |
| Core / specialised / generic | aggregating batteries into grid services = Enel core; vehicle-battery and battery-management technology = non-core specialised → **ally** |
| Overlap | 56% of Toyota's CPC groups are Enel's groups (LG 30%); Toyota covers 10% of Enel's groups → high absorptive capacity, low conflict |
| Time | 2027 V2G/demand-response pilot (Italy, Spain); 2028 second-life storage at an Enel site; 2029 JV go/no-go |
| Risks | freedom to operate and IP leakage; dependency and scale (complement to BESS procurement, walk-away 2029) |

**Enel's three questions.** (1) The sector grows 18.8% a year, driven by China, unconcentrated but with State Grid at 17%.
(2) Grid control and energy management, safety, hydrogen and long-duration mechanical/thermal storage grow; the fastest CPC
groups of 2020–22 are digital operation of storage, fire suppression for battery systems, heat storage and compressors;
flow batteries, sodium and supercapacitors fade, and their leaders have the weakest newest filings. (3) Ally with Toyota;
keep LG as a non-Chinese BESS supplier; watch ESS Tech as an option on long duration.

## References

Arts, Hou & Gomez (2021), *Research Policy* 50(2) · Brockhoff (1992), *R&D Management* 22(1) · Ernst (1998), *R&D Management* 28(4) · Fleming (2001), *Management Science* 47(1) · Hall, Jaffe & Trajtenberg (2001), NBER WP 8498 · Han et al. (2022), *PLOS ONE* 17(12): e0278523 · Harhoff, Scherer & Vopel (2003), *Research Policy* 32(8) · Kelly, Papanikolaou, Seru & Taddy (2021), *AER: Insights* 3(3) · Lerner (1994), *RAND Journal of Economics* 25(2) · Lundberg & Lee (2017), NeurIPS · Patel & Pavitt (1997), *Research Policy* 26(2) · Prahalad & Hamel (1990), *HBR* · Teece (1986), *Research Policy* 15(6) · Trajtenberg, Henderson & Jaffe (1997), *Economics of Innovation and New Technology* 5(1) · Verhoeven, Bakker & Veugelers (2016), *Research Policy* 45(3) · Xu et al. (2024), *Technological Forecasting and Social Change*. Market and regulatory sources: listed at the end of the Step 6 notebook.
