# Step 4 · Future value of firms

**Notebook:** [`04_step4_future_value.ipynb`](04_step4_future_value.ipynb) · module: [`s4.py`](s4.py) · extraction: [`../tip/02_tip_extract_s4.py`](../tip/02_tip_extract_s4.py) · method: kick-off slide (Step 4, *prove it works*), lecture *Predicting future value* (23 Nov), TIP tutorial 5 (`50_predicting_future_value`), the course papers (Han et al. 2022; Xu et al. 2024)

**Question.** Which of the ten firms of Step 3 will be strong tomorrow? Grants and citations do not exist yet for recent filings, so each firm's **newest filings (priority 2020–2022)** are scored with signals that exist **when the application is published** (no leakage).

**Ingredients (19, at the first publication).** Team and applicants; family size and PCT request at publication; backward citations per cited family, closeness to science (non-patent literature), originality (Trajtenberg et al. 1997), age of the prior art and X/Y share (Han et al. 2022); new CPC pairs and new pairs across sections (Fleming 2001; Verhoeven et al. 2016); breadth; entry into fast-growing CPC groups (course construct); text novelty with backward IDF (Kelly et al. 2021). Citations count only if published within 12 months of the family's first publication (checked: Chinese and PCT citations sit on the first publication, US ones on grants years later).

**Target (supervised road).** Highly cited = top 20% of 3-year forward citations **within priority year × office of first filing** (with the tutorial's year-only cohort, US- and CN-first families are highly cited 3–6 times more often than JP-, KR- or Europe-first ones; the tutorial's version is a robustness check).

| Result | Value |
|---|---|
| Test 2016–19 (trained on 2008–15): best model, logistic regression | AP **0.248** vs 0.199 best single ingredient, 0.170 chance; gain 90% CI [0.034, 0.063] |
| Last check on the newest families 2020–22 (outcome known in 2025) | AP 0.235–0.255 vs 0.16 chance; firm level: predicted vs actual ρ **0.78** |
| Back-test: time frozen at 2014–2018 (35–58 firms each), only data public at each freeze (`8_backtest_observability.csv`) | model mean ρ 0.22 with later quality and 0.43 with 5-year citations (chance 95th pct 0.15 / 0.10); patent count −0.05 / 0.15; firm's past highly cited share 0.19 / 0.63 |
| Chosen future score (rule fixed in advance) | **model mean**: average probability that a newest family (2020–22) becomes highly cited. The rule-based recipe (previously chosen, before the back-test was tightened) is a variant |

| Rank | Firm | Future score (%) | 90% interval |
|---|---|---|---|
| 1 | Toyota (with PPES) | 28.4 | 25–31 |
| 2 | LG | 22.0 | 19–25 |
| 3 | Huawei | 18.4 | 17–20 |
| 4 | Siemens | 16.3 | 15–18 |
| 5 | Sungrow | 15.1 | 14–16 |
| 6 | ESS Tech | 14.7 | 13–17 |
| 7–10 | Lotte Chemical, Rongke Power, Panasonic, Sumitomo Electric | 13.2, 12.5, 12.5, 11.5 | |

Toyota is first in every bootstrap draw and under every variant (four models, two other targets, latest filings, rule-based recipe: ρ 0.73–0.96 with the chosen score; SVM 0.28). Present and future: ρ −0.19.

![Back-test](outputs/8_backtest_rolling.png)
![Future score](outputs/9_future_score.png)
![Models vs baselines](outputs/3_model_vs_baselines.png)

**For Step 5:** [`outputs/step4_future_score.csv`](outputs/step4_future_score.csv) and the bootstrap draws [`outputs/9_future_bootstrap.csv`](outputs/9_future_bootstrap.csv).
