# Step 3 · Present value of firms

**Notebook:** [`03_step3_present_value.ipynb`](03_step3_present_value.ipynb) · module: [`s3.py`](s3.py) · method: kick-off slides (Step 3), TIP tutorial 4 (`40_present_value_score`), Step 6 lecture (7 Dec), textbook ch. 8

**Window: priority years 2015–2019.** The present score is *what has already happened to the patents* (tutorial 40): it needs 5-year citations and decided applications, and both drop after 2019 in our data. The newest filings (2020–2022) are scored in Step 4 (tutorial 50), so the two axes of the Magic Quadrant stay independent.

**Perimeter.** Only utility-scale families: grid, generation or stationary context in the title/abstract, or a stationary-by-nature technology (flow, pumped hydro, compressed air, grid control). It drops cells and vehicle devices without grid use, as the team rulebook (ASTRA V4, rules R02 and R10) asks. Validated: on the Step-0 blind sample precision rises from 0.76 to 0.85 keeping 95% of true positives; 82% agreement with the rulebook's Gate U on the team ground truth.

**Firms: 10 acquirable companies** (the Step 6 lecture asks for 8–10): the 6 largest portfolios of 2015–19 and the 4 largest new portfolios of 2020–22 among the others. State Grid and China Southern Power Grid are benchmarks.

| Dimension | Indicator | Weight |
|---|---|---|
| Volume | share of the sector's families | 0.25 |
| Influence | citations within 5 years ÷ mean of same priority year and CPC subclass | 0.25 |
| Success | grants vs applications of the same office and year | 0.20 |
| Globalization | offices per family | 0.30 |

Combined by Reciprocal Rank Fusion; each rank has a 90% interval from 5,000 weight simulations and 500 bootstrap samples; 17 alternative choices tested.

| Rank | Firm | Role | Present score |
|---|---|---|---|
| 1 | ESS Tech (US) | rising | 85 |
| 2 | Sumitomo Electric (JP) | present leader | 82 |
| 3 | Sungrow (CN) | rising | 76 |
| 4–9 | Panasonic, LG, Toyota (with PPES), Siemens, Huawei, Rongke Power | | 68–74 |
| 10 | Lotte Chemical (KR) | present leader | 66 |

ESS Tech and Sumitomo Electric are first or second in 98–100% of the simulations; positions 4–9 overlap and should be read as a group. Half of the ten were flow-battery specialists in 2015–19; the rising firms (Huawei, Sungrow, Toyota, ESS Tech) gained share in 2020–22 while every present leader lost it.

![Present score](outputs/8_present_score.png)
![Rank intervals](outputs/9_2_rank_intervals.png)
![Technology profile](outputs/10_technology_profile.png)

**For Steps 4–5:** [`outputs/step3_present_score.csv`](outputs/step3_present_score.csv) (the 10 firms, indicators, score, uncertainty) and [`outputs/3_selected_firms.csv`](outputs/3_selected_firms.csv).

**First version (window 2020–2023, 30 firms):** archived in [`archive_v1_2020_23/`](archive_v1_2020_23), with the reason it was replaced.
