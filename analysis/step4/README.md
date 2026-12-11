# Step 4 · Future value of firms

**Notebook:** [`04_step4_future_value.ipynb`](04_step4_future_value.ipynb) · module: [`s4.py`](s4.py) · extraction: [`../tip/02_tip_extract_s4.py`](../tip/02_tip_extract_s4.py) · method: kick-off slide (Step 4, *prove it works*), lecture *Predicting future value* (23 Nov), TIP tutorial 5 (`50_predicting_future_value`), the course papers (Han et al. 2022; Xu et al. 2024)

**Question.** Which of the ten firms of Step 3 will be strong tomorrow? Grants and citations do not exist yet for recent filings, so each firm's **newest filings (priority 2020–2022)** are scored with signals that exist **when the application is published** (no leakage).

**Ingredients (19, at the first publication).** Team and applicants; family size and PCT request at publication; backward citations per cited family, closeness to science (non-patent literature), originality (Trajtenberg et al. 1997), age of the prior art and X/Y share (Han et al. 2022); new CPC pairs and new pairs across sections (Fleming 2001; Verhoeven et al. 2016); breadth; entry into fast-growing CPC groups (course construct); text novelty with backward IDF (Kelly et al. 2021). Citations count only if published within 12 months of the family's first publication (checked: Chinese and PCT citations sit on the first publication, US ones on grants years later).

**Target (supervised road).** Highly cited = top 20% of 3-year forward citations **within priority year × office of first filing** (with the tutorial's year-only cohort, US- and CN-first families are highly cited 3–6 times more often than JP-, KR- or Europe-first ones; the tutorial's version is a robustness check).

| Result | Value |
|---|---|
| Test 2016–19 (trained on 2008–15): best model, logistic regression | AP **0.248** vs 0.199 best single ingredient, 0.170 chance; gain 90% CI [0.034, 0.063] |
| Last check on the newest families 2020–22 (outcome known in 2025) | AP 0.235–0.255 vs 0.16 chance; firm level: predicted vs actual ρ **0.78** |
| Back-test: time frozen at 2014, 2015, 2016, 2017, 2018 (48–68 firms each) | rule-based recipe ρ 0.27 with later quality and 0.29 with 5-year citations (chance 95th pct 0.13 / 0.10); patent count −0.20 |
| Chosen future score (rule fixed in advance) | **rule-based recipe for Enel**: growth .20, hot subfields .20, new recombination .15, text novelty .15, originality .10, science .10, reach .10 |

| Rank | Firm | Future score (100 = average firm) | 90% interval |
|---|---|---|---|
| 1 | Toyota (with PPES) | 173 | 144–210 |
| 2 | Huawei | 148 | 132–166 |
| 3 | LG | 138 | 96–178 |
| 4 | Sungrow | 120 | 101–144 |
| 5 | Siemens | 111 | 86–139 |
| 6 | ESS Tech | 93 | 75–115 |
| 7 | Panasonic | 75 | 43–120 |
| 8–10 | Rongke Power, Lotte Chemical, Sumitomo Electric | 51, 47, 46 | |

Toyota is first under every variant (four models, two other targets, latest filings 2023–24: ρ 0.78–0.96 with the chosen score). Present and future are **not correlated** (ρ −0.03).

![Back-test](outputs/8_backtest_rolling.png)
![Future score](outputs/9_future_score.png)
![Models vs baselines](outputs/3_model_vs_baselines.png)

**For Step 5:** [`outputs/step4_future_score.csv`](outputs/step4_future_score.csv) and the bootstrap draws [`outputs/9_future_bootstrap.csv`](outputs/9_future_bootstrap.csv).
