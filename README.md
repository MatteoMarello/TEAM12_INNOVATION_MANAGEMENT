<div align="center">

# ⚡ Team 12 · Patent landscape of utility-scale electricity storage

**Innovation Management · Politecnico di Torino · client: Enel**

A reproducible patent analysis built on **PATSTAT PROD** (EPO TIP), from data collection to the value of each competitor.

![PATSTAT](https://img.shields.io/badge/data-PATSTAT_PROD-1f6feb)
![families](https://img.shields.io/badge/patent_families-57%2C283-8250df)
![window](https://img.shields.io/badge/windows-2020--23_landscape_·_2015--19_present_score-2ea44f)
![steps](https://img.shields.io/badge/steps_done-0_·_1_·_2_·_3_·_4_·_5_·_6-orange)
![cost](https://img.shields.io/badge/cost-0_€-lightgrey)

![Overview](docs/img/overview.png)
<sub>Panel 3: dark bars = non-Chinese firms, light bars = Chinese firms, ↑ = rising firm. P(top 3) = share of 5,000 weight simulations in which the firm ranks in the top 3.</sub>

</div>

---


### Two levels of reproducibility
- **From the public files** (no PATSTAT access): every table and figure of Steps 1–6 is in `analysis/step*/outputs/`; `pip install -r analysis/requirements-analysis.txt && pytest tests` checks the key invariants (EU flag by firm, back-test uses only data public at each freeze, quadrant = future score, Toyota reading).
- **The whole pipeline** needs EPO TIP access: `analysis/tip/*.py` extract the private inputs into `analysis/data_private/` (gitignored, PATSTAT terms), then the notebooks run in order. Step 0 also needs the team's labelled files and a GPU (`requirements.txt`).

## The client's questions and our answers

Enel asked three questions about utility-scale electricity storage. Short answers from Steps 0–6:

| Enel's question | Short answer | Where |
|---|---|---|
| **Is the sector healthy?** | Yes, and fast-growing: **18.8% a year** since 2010, against 6.1% for all patents. Its share of world patenting went from 6 to 28 families per 10,000. Growth comes from China (+199% between 2016–19 and 2020–23); inventions first filed elsewhere are flat. | [Step 1](analysis/step1) |
| **Which segments grow, which fade?** | Growing: **grid control & energy management** (+194%, 46% of the field), battery safety and long-duration storage (compressed air, gravity, pumped hydro, thermal); the fastest CPC groups of 2020–22 are the digital operation of storage and fire suppression for battery systems. Fading: flow batteries, sodium and other non-lithium chemistries, supercapacitors, and the flow-battery leaders have the weakest newest filings. | [Step 1](analysis/step1), [Step 2](analysis/step2), [Step 4](analysis/step4) |
| **Which players to buy or partner with?** | **Ally with Toyota (with PPES)**, the strongest Visionary of the quadrant: a co-development alliance that turns Toyota's vehicle and second-life batteries into grid storage managed by Enel, with a joint-venture option in 2029. Today's strongest portfolios (ESS Tech, Sumitomo Electric: flow batteries) have weak newest filings; Huawei and Sungrow fall under the EU rule on high-risk inverter suppliers; LG is a supplier, not a gap-filler. | [Step 3](analysis/step3), [Step 4](analysis/step4), [Step 5](analysis/step5), [Step 6](analysis/step6) |

---

## The steps

| | Step | What we did | Main result | Open |
|---|---|---|---|---|
| **0** | **Data** | Retrieval from PATSTAT PROD with all the team's criteria; fine-tuned PatentSBERTa + active learning; blind validation on 250 patents | **57,283** CORE + ENABLING families; F1 0.69 on the blind sample (team's earlier methods: 0.43 and 0.57) | [method](docs/METODO.md) · [report](docs/REPORT_TECNICO.md) |
| **1** | **General description** | Volume and growth vs all PATSTAT and Y02E; CPC, WIPO fields and 15 validated technology segments; offices, applicant and inventor countries; patents vs secrecy | CAGR 18.8%; 80% Chinese applicants; outside China 43–49% of families have a PCT filing (4× the average) | [notebook](analysis/step1/01_step1_sector_description.ipynb) |
| **2** | **Competitive landscape** | Applicant names merged into corporate groups (tested on the course gold standard and a blind audit); six concentration measures; entrants; countries; segment leaders; PEST | CR4 23%, HHI 0.025; concentration rising since 2010 **only among state-owned groups** | [notebook](analysis/step2/02_step2_competitive_landscape.ipynb) · [PEST](analysis/step2/PEST.md) |
| **3** | **Present value** | Clarivate's four dimensions (volume, influence, success, globalization) on **mature patents, 2015–19** (5-year citations, decided grants), inside a validated utility-scale perimeter; **10 firms**: the 6 strongest today + 4 rising; rank fusion; uncertainty by simulation | ESS Tech and Sumitomo Electric first or second in 98–100% of simulations; Sungrow third; the middle of the ranking is a group, not an order | [notebook](analysis/step3/03_step3_present_value.ipynb) |
| **4** | **Future value** | 19 ingredients known within 12 months of first publication (new TIP extraction: 602k citations); target within priority year × office; four models vs the literature's single ingredients; **time frozen five times (2014–18)** to prove it works; rule-based recipe for Enel chosen by a rule fixed in advance | Model AP 0.248 vs 0.199 best ingredient (test 2016–19), confirmed on 2020–22; back-test ρ 0.27–0.29 vs chance 0.10–0.13, patent count negative; **Toyota 173, Huawei 148, LG 138** | [notebook](analysis/step4/04_step4_future_value.ipynb) |
| **5** | **Magic Quadrant** | present (Step 3) × future (Step 4), median lines, bubble = families; category probabilities from 5,000 joint draws; 12 alternative combinations | Leaders Sungrow, LG · Challengers ESS Tech, Sumitomo, Panasonic · **Visionaries Toyota (89%), Huawei, Siemens** · Niche Rongke, Lotte; present vs future ρ −0.03 | [notebook](analysis/step5/05_step5_magic_quadrant.ipynb) |
| **6** | **Recommendation** | Enel's own 255 families (AS-IS) vs its plans (TO-BE); category from the gap; VRIO, RTA, overlap, scope/size/experience; core vs specialised vs generic | **Ally with Toyota (with PPES)**: co-development on grid storage from vehicle and second-life batteries, JV option 2029; risks: FTO/IP, dependency and scale | [notebook](analysis/step6/06_step6_recommendation.ipynb) |

📖 **Every choice, with its reason and the test behind it:** [`docs/STEPS_1_3.md`](docs/STEPS_1_3.md) (Steps 1–3) · [`docs/STEPS_4_6.md`](docs/STEPS_4_6.md) (Steps 4–6) · [`docs/METODO.md`](docs/METODO.md) (Step 0, Italian) · [`docs/REPORT_TECNICO.md`](docs/REPORT_TECNICO.md) (Step 0, technical report)

---

## How the pipeline fits together

```mermaid
flowchart LR
    A[(PATSTAT PROD<br/>EPO TIP)] --> B[Step 0<br/>retrieval + classifier<br/>57,283 families]
    B --> T[TIP extraction<br/>applicants · citations<br/>offices · benchmarks]
    T --> C[common/<br/>name resolution<br/>corporate groups<br/>technology segments]
    C --> S1[Step 1<br/>size · growth<br/>technologies · geography]
    C --> S2[Step 2<br/>concentration · entrants<br/>leaders · PEST]
    S2 -->|firms| S3[Step 3<br/>present value score]
    T --> S4[Step 4<br/>future value score<br/>back-tested]
    S3 --> S5[Step 5<br/>Magic Quadrant]
    S4 --> S5
    S5 --> S6[Step 6<br/>recommendation<br/>to Enel]
```

Methods follow Prof. Ascione's TIP tutorials (`tutorial_0/02`, `tutorial_1/11`, `tutorial_4/40`, `tutorial_5/50`), the course slides and lectures (*Predicting future value*, *Matching the client's needs*), the papers posted for the future score and the textbook (ch. 8, *What is a patent worth?*).

**How we checked our own work**

| Check | Result |
|---|---|
| Step 0 classifier on 250 blind patents | F1 0.69 (0.62 on a second, pre-registered test) |
| Name merging on the course gold standard | F1 **0.93** on the names outside shared brands (v1: 0.004) |
| Blind audit of 160 merged name pairs | precision **0.96** |
| Technology segments on 330 blind patents | precision ≥ 0.75 in 14 of 15 segments |
| Utility-scale perimeter on the Step-0 blind sample and the team ground truth | precision 0.76 → **0.85** keeping 95% of true positives; 82% agreement with the rulebook's Gate U |
| Step 3 ranking under 17 alternative choices | top two stable; Spearman median **0.79** |
| Step 4 model on later years (test 2016–19; newest 2020–22) | AP **0.248** vs 0.17 chance; 0.235–0.255 vs 0.16 on the newest families |
| Step 4 score with time frozen five times (2014–18, 35–58 firms each, only data public at each date) | model mean ρ **0.22** with later quality, **0.43** with 5-year citations (chance 95th pct 0.15 / 0.10; patent count −0.05 / 0.15); the firm's past citation record beats us on 5-year citations (0.63) |
| Step 5 categories under 5,000 joint draws and 12 score combinations | Toyota Visionary in 89% of draws and 12/12 combinations |

---

## Repository structure

```
├── analysis/                Steps 1–6
│   ├── common/              name resolution, 50+ corporate groups with sources, technology segments
│   ├── tip/                 SQL extraction scripts run on EPO TIP
│   ├── step1/               sector description      · notebook + outputs/
│   ├── step2/               competitive landscape   · notebook + PEST.md + outputs/
│   ├── step3/               present value score     · notebook + outputs/
│   ├── step4/               future value score      · notebook + s4.py + outputs/
│   ├── step5/               Magic Quadrant          · notebook + outputs/
│   └── step6/               recommendation to Enel  · notebook + outputs/
├── src/ notebooks/ scripts/ Step 0 pipeline (retrieval, training, active learning, inference)
├── evaluation/ results/     Step 0 blind evaluation and metrics
├── data/                    family IDs, labels and probabilities (no texts)
└── docs/                    method documents and figures
```

## Reproduce

```bash
# Step 0 · EPO TIP: notebooks/01_TIP_PROD_RETRIEVAL_V2.ipynb, then on Kaggle (free 2×T4 GPU):
bash scripts/kaggle_run.sh            # retraining → active learning → inference → export
python evaluation/eval_blind.py       # blind evaluation

# Steps 1–3 · run the scripts in analysis/tip/ on EPO TIP, put the exports in analysis/data_private/,
# then run the notebooks in order: step1 → step2 → step3 → step4 → step5 → step6
# (step4 needs the exports of tip/02 and tip/03 in data_private/s4/; about 5 minutes on 2 CPU cores)
python docs/img/make_overview.py      # the overview figure above, from the published outputs
```

## Data and terms of use

This repository is **public**, so it holds only code, aggregated results, family IDs with labels, and organisation names. **PATSTAT titles and abstracts, raw exports and names of individual applicants and inventors are not published**: the EPO TIP Terms of Use (art. 4) limit their use outside the platform, and personal names are personal data. The full data set stays inside the team. See [`data/README.md`](data/README.md).

## Credits

Work of **Team 12**. Step 0 reuses the CPC taxonomy, keywords and rules of Dani's and Luca's Step 0, the team's 300 manual labels and the shared ASTRA V4 policy. Steps 1 and 2 start from Luca's and Amir's notebooks, corrected and extended. Details in [`docs/METODO.md`](docs/METODO.md#cosa-abbiamo-preso-dal-lavoro-del-team) and [`docs/STEPS_1_3.md`](docs/STEPS_1_3.md).
