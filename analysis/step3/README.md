# Step 3 · Present value of firms

**Notebook:** [`03_step3_present_value.ipynb`](03_step3_present_value.ipynb) · module: [`s3.py`](s3.py) · method: TIP tutorial 4 (`40_present_value_score`), textbook ch. 8

Four Clarivate dimensions for the 30 largest companies of 2020–23:

| Dimension | Indicator | Weight |
|---|---|---|
| Volume | share of the sector's families | 0.25 |
| Influence | citations from **other** groups, ÷ mean of same year and CPC class | 0.25 |
| Success | grants vs applications of the same office and year | 0.20 |
| Globalization | offices per family | 0.30 |

Combined by Reciprocal Rank Fusion; each rank comes with a 90% interval from 5,000 weight simulations and 500 bootstrap samples.

**Acquirable firms:** 🥇 Toyota/PPES · 🥈 Huawei · 🥉 Sungrow · then LG, CATL, Honda. Robust to 12 alternative methods (Spearman 0.82–0.99). Tesla (10% of the 2025 BESS market) has no family in the 2020–23 set: market leaders protect know-how by secrecy.

![Present score](outputs/8_present_score.png)
![Rank intervals](outputs/9_2_rank_intervals.png)
![Technology profile](outputs/11_technology_profile.png)

**For Step 5:** [`outputs/step3_present_score.csv`](outputs/step3_present_score.csv) (all 30 firms) and [`outputs/12_1_present_score_acquirable.csv`](outputs/12_1_present_score_acquirable.csv).
