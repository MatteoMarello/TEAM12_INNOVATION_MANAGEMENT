<div align="center">

# ⚡ Team 12 · Patent landscape of utility-scale electricity storage

**Innovation Management · Politecnico di Torino · client: Enel**

A reproducible patent analysis built on **PATSTAT PROD** (EPO TIP), from data collection to the value of each competitor.

![PATSTAT](https://img.shields.io/badge/data-PATSTAT_PROD-1f6feb)
![families](https://img.shields.io/badge/patent_families-57%2C283-8250df)
![window](https://img.shields.io/badge/windows-2020--23_landscape_·_2015--19_present_score-2ea44f)
![steps](https://img.shields.io/badge/steps_done-0_·_1_·_2_·_3-orange)
![cost](https://img.shields.io/badge/cost-0_€-lightgrey)

![Overview](docs/img/overview.png)
<sub>Panel 3: dark bars = non-Chinese firms, light bars = Chinese firms, ↑ = rising firm. P(top 3) = share of 5,000 weight simulations in which the firm ranks in the top 3.</sub>

</div>

---

## The client's questions and our answers

Enel asked three questions about utility-scale electricity storage. Short answers from Steps 0–3:

| Enel's question | Short answer | Where |
|---|---|---|
| **Is the sector healthy?** | Yes, and fast-growing: **18.8% a year** since 2010, against 6.1% for all patents. Its share of world patenting went from 6 to 28 families per 10,000. Growth comes from China (+199% between 2016–19 and 2020–23); inventions first filed elsewhere are flat. | [Step 1](analysis/step1) |
| **Which segments grow, which fade?** | Growing: **grid control & energy management** (+194%, 46% of the field) and long-duration storage (compressed air, gravity, pumped hydro, thermal). Fading: flow batteries, sodium and other non-lithium chemistries, supercapacitors. | [Step 1](analysis/step1), [Step 2](analysis/step2) |
| **Which players to buy or partner with?** | On mature patents (2015–19), the most valuable portfolios among acquirable firms belong to **ESS Tech** (US, iron-flow batteries) and **Sumitomo Electric** (JP, vanadium flow), then **Sungrow** (CN, power conversion). **Huawei, Sungrow, Toyota (with PPES) and ESS Tech** are rising fastest in 2020–22: Step 4 scores their future. State Grid dominates by volume (17% of families) but is state-owned; market leaders such as Tesla patent little. | [Step 3](analysis/step3) |

---

## The steps

| | Step | What we did | Main result | Open |
|---|---|---|---|---|
| **0** | **Data** | Retrieval from PATSTAT PROD with all the team's criteria; fine-tuned PatentSBERTa + active learning; blind validation on 250 patents | **57,283** CORE + ENABLING families; F1 0.69 on the blind sample (team's earlier methods: 0.43 and 0.57) | [method](docs/METODO.md) · [report](docs/REPORT_TECNICO.md) |
| **1** | **General description** | Volume and growth vs all PATSTAT and Y02E; CPC, WIPO fields and 15 validated technology segments; offices, applicant and inventor countries; patents vs secrecy | CAGR 18.8%; 80% Chinese applicants; outside China 43–49% of families have a PCT filing (4× the average) | [notebook](analysis/step1/01_step1_sector_description.ipynb) |
| **2** | **Competitive landscape** | Applicant names merged into corporate groups (tested on the course gold standard and a blind audit); six concentration measures; entrants; countries; segment leaders; PEST | CR4 23%, HHI 0.025; concentration rising since 2010 **only among state-owned groups** | [notebook](analysis/step2/02_step2_competitive_landscape.ipynb) · [PEST](analysis/step2/PEST.md) |
| **3** | **Present value** | Clarivate's four dimensions (volume, influence, success, globalization) on **mature patents, 2015–19** (5-year citations, decided grants), inside a validated utility-scale perimeter; **10 firms**: the 6 strongest today + 4 rising; rank fusion; uncertainty by simulation | ESS Tech and Sumitomo Electric first or second in 98–100% of simulations; Sungrow third; the middle of the ranking is a group, not an order | [notebook](analysis/step3/03_step3_present_value.ipynb) |
| 4 | Future value | *to do* | | |
| 5 | Magic Quadrant | *to do* (input: `analysis/step3/outputs/step3_present_score.csv`) | | |
| 6 | Recommendation | *to do* | | |

📖 **Every choice, with its reason and the test behind it:** [`docs/STEPS_1_3.md`](docs/STEPS_1_3.md) (Steps 1–3) · [`docs/METODO.md`](docs/METODO.md) (Step 0, Italian) · [`docs/REPORT_TECNICO.md`](docs/REPORT_TECNICO.md) (Step 0, technical report)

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
    S3 --> S5[Step 5<br/>Magic Quadrant]
```

Methods follow Prof. Ascione's TIP tutorials (`tutorial_0/02`, `tutorial_1/11`, `tutorial_4/40`), the course slides and the textbook (ch. 8, *What is a patent worth?*).

**How we checked our own work**

| Check | Result |
|---|---|
| Step 0 classifier on 250 blind patents | F1 0.69 (0.62 on a second, pre-registered test) |
| Name merging on the course gold standard | F1 **0.93** on the names outside shared brands (v1: 0.004) |
| Blind audit of 160 merged name pairs | precision **0.96** |
| Technology segments on 330 blind patents | precision ≥ 0.75 in 14 of 15 segments |
| Utility-scale perimeter on the Step-0 blind sample and the team ground truth | precision 0.76 → **0.85** keeping 95% of true positives; 82% agreement with the rulebook's Gate U |
| Step 3 ranking under 17 alternative choices | top two stable; Spearman median **0.79** |

---

## Repository structure

```
├── analysis/                Steps 1–3
│   ├── common/              name resolution, 50+ corporate groups with sources, technology segments
│   ├── tip/                 SQL extraction scripts run on EPO TIP
│   ├── step1/               sector description      · notebook + outputs/
│   ├── step2/               competitive landscape   · notebook + PEST.md + outputs/
│   └── step3/               present value score     · notebook + outputs/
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
# then run the notebooks in order: step1 → step2 → step3 (pure pandas, about a minute each)
python docs/img/make_overview.py      # the overview figure above, from the published outputs
```

## Data and terms of use

This repository is **public**, so it holds only code, aggregated results, family IDs with labels, and organisation names. **PATSTAT titles and abstracts, raw exports and names of individual applicants and inventors are not published**: the EPO TIP Terms of Use (art. 4) limit their use outside the platform, and personal names are personal data. The full data set stays inside the team. See [`data/README.md`](data/README.md).

## Credits

Work of **Team 12**. Step 0 reuses the CPC taxonomy, keywords and rules of Dani's and Luca's Step 0, the team's 300 manual labels and the shared ASTRA V4 policy. Steps 1 and 2 start from Luca's and Amir's notebooks, corrected and extended. Details in [`docs/METODO.md`](docs/METODO.md#cosa-abbiamo-preso-dal-lavoro-del-team) and [`docs/STEPS_1_3.md`](docs/STEPS_1_3.md).
