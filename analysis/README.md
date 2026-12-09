# Steps 1–3 · analysis

Code and aggregated results of Steps 1–3 of the Team 12 project (utility-scale electricity storage, client Enel).
Method, choices and results: [`docs/STEPS_1_3.md`](../docs/STEPS_1_3.md). Each step folder has its own README with the main results.

```
analysis/
├── common/        shared by all steps
│   ├── entity.py              name cleaning, brand key, gold-standard metrics
│   ├── groups.py              50+ corporate groups of the sector, each with a public source
│   ├── segments.py            15 technology segments (rules on title/abstract + stable CPC codes)
│   ├── validate_segments.py   blind validation of the segments (needs the private samples)
│   ├── validate_perimeter.py  validation of the utility-scale perimeter used in Step 3
│   └── cpc_subclass_titles_2026_08.json
├── tip/           SQL extraction scripts run on EPO TIP (PATSTAT PROD)
├── step1/         01_step1_sector_description.ipynb (+ .py source) · outputs/
├── step2/         02_step2_competitive_landscape.ipynb · s2v2.py · PEST.md · outputs/
├── step3/         03_step3_present_value.ipynb · s3.py · outputs/
└── data_private/  NOT in the repository: PATSTAT exports (titles, abstracts, personal names)
```

**Run order:** step1 → step2 → step3. Each notebook is pure pandas and runs in about a minute once
`data_private/` holds the TIP exports (`apps`, `persons`, `fcit`, `xi`, `citing_applicants`, `wipo`, `benchmark_*`)
and the Step 0 file `step0_primary_min.csv.gz`. The `.py` files are the notebooks' sources (jupytext percent format).

**What is published:** code, aggregated tables and charts, DOCDB family IDs with segment labels, organisation names.
**What is not:** titles and abstracts (PATSTAT texts), names of individual applicants and inventors, raw exports.
