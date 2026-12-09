# Steps 1–3: method, choices and results

**Team 12 · Innovation Management (Politecnico di Torino) · client: Enel · sector: utility-scale electricity storage**

This document explains *what* Steps 1–3 do, *why* each choice was made, and *how* each choice was tested. The notebooks in [`analysis/`](../analysis) contain the code, every number and a reading of each table. All three follow Prof. Ascione's TIP tutorials (`tutorial_0/02`, `tutorial_1/11`, `tutorial_4/40`) and the course textbook (ch. 8).

| Step | Notebook | Based on |
|---|---|---|
| 1 · General description | [`analysis/step1/01_step1_sector_description.ipynb`](../analysis/step1/01_step1_sector_description.ipynb) | Luca's Step 1, revised |
| 2 · Competitive landscape | [`analysis/step2/02_step2_competitive_landscape.ipynb`](../analysis/step2/02_step2_competitive_landscape.ipynb) | Amir's Step 2, revised |
| 3 · Present value of firms | [`analysis/step3/03_step3_present_value.ipynb`](../analysis/step3/03_step3_present_value.ipynb) | new, tutorial 40 (revised 9 Dec 2026) |

---

## 1 · Data and flow

```
Step 0 (57,283 CORE + ENABLING families, PATSTAT PROD)
   └─ TIP extraction (analysis/tip/*.py) ─ applications, applicants, inventors, citations, X/I citations,
                                           citing applicants, WIPO fields, PATSTAT-wide benchmarks
        └─ analysis/common/  entity resolution · corporate groups · technology segments
             ├─ step1  size, growth, technologies, geography, appropriability
             ├─ step2  entities, concentration, entrants, countries, segments, PEST  → entity links
             └─ step3  four Clarivate dimensions on 2015–19, utility-scale perimeter, 10 firms, uncertainty, profiles, market check
```

Raw PATSTAT exports (with titles, abstracts and personal names) stay in `analysis/data_private/` and are **not** in this public repository (TIP terms; GDPR). The repository holds code, aggregated outputs, family IDs with labels, and organisation names.

**Common conventions (all steps).** Unit = DOCDB family. Priority year = smallest `earliest_filing_year` among the family's patent-of-invention members (tutorial 02 rule). Analysis window **2020–2023**, comparison window 2016–2019 (same length). 2024–2025 shown but never used for growth.

---

## 2 · Step 1: general description

### Choices

| Choice | Alternatives considered | Why this one | How it was checked |
|---|---|---|---|
| Last complete year 2023 | 2022 (Luca); 2024 | PATSTAT-wide family counts: 2023 and 2024 follow the trend, 2025 collapses (1.86 M vs 2.65 M; PCT share 1.6% vs 10–11%). 2024 counts are almost complete but its families are still growing (PCT national phases, grants, citations), so 2024 is shown but not used | benchmark table §1.2 |
| Growth compared with **all PATSTAT** and with **Y02E** | none (Luca switched the benchmark off) | tutorial 02 §7.2 requires it; Y02E is the closest similar field | same unit and date rule for all three series (TIP SQL in `tip_extract_s1.py`) |
| Applicant country from the **Step 2 entity** (group → PATSTAT → priority office) | raw `person_ctry_code` (Luca) | the raw field is empty for most Chinese applicants: Luca's table had 83% "Unknown" in 2020–23 and China at 2% | corrected: China 80% (consistent with 86% of families first filed in China) |
| Inventor countries with fallback to the priority office | PATSTAT only | 79% of inventor countries are empty | reported also on the families with PATSTAT inventor countries only (the fallback makes the full table partly circular) |
| CPC subclass mix + H02J revision check | subclass mix only | the 2026 H02J revision could bias H02J trends | at subclass level the rise of H02J (29% → 66% of families) is real; the artefact only affects subgroup-level growth |
| WIPO 35 fields | not in Luca's version | tutorial 02 §8.2 | family weight = mean of its applications' field weights |
| **Technology segments** (15 rule-based, multi-label: 10 storage technologies, 5 enabling functions) | CPC subgroups; topic models | they answer *which technologies* in the client's language and are robust to reclassification | two blind samples judged by an independent reviewer: 180 rule hits (precision) and 150 random families tagged from scratch (recall). After tightening the rules every segment has lenient precision ≥ 0.75 except pumped hydro (0.62 on hits, 0.83 on the random sample); recall 0.70–1.00 except the small non-lithium class |
| Appropriability from **three kinds of evidence** | one company example (Luca) | there is no direct measure of secrecy in patent data | (a) PCT share and offices per family vs all patents and Y02E, split by origin; (b) surveys (Cohen, Nelson & Walsh 2000; Arundel 2001); (c) sector evidence (IEA–EPO 2020, Fluence 10-K, Tesla 2014 pledge, Chinese export controls 2025) |

### Results for the deck

- **Fast growth, gaining weight:** CAGR 2010–2023 18.8% (all PATSTAT 6.1%, Y02E 9.0%); +115% from 2016–19 to 2020–23 (all patents +11%); 6 → 28 families per 10,000 PATSTAT families.
- **The boom is Chinese:** families first filed in China +199% between the windows; first filed elsewhere +1% (flat).
- **From storing to operating storage:** grid control & energy management is 46% of 2020–23 families (+194%); ENABLING families went from 48% (2010) to 74% (2023); IT fields of WIPO grow fastest.
- **Growing technologies:** compressed/liquid air +182%, flywheel/gravity +168%, pumped hydro +147%, thermal +135%, hydrogen +332% (small base). **Fading:** flow batteries +22%, non-lithium chemistries +27%, supercapacitors +59% (all below the sector's +115%).
- **Where:** applicants 80% Chinese, then Japan 5%, Korea and US 4%, Germany 2%.
- **Appropriability:** inventions first filed outside China keep 43–49% PCT shares and 2.0–2.4 offices per family (about four times the PATSTAT average): patents matter to their owners. Chinese first filings stay home (2.5% PCT). Integrators (Tesla, Fluence) protect know-how and software by secrecy and speed.

---

## 3 · Step 2: competitive landscape

### Entity resolution: the choice that changes every number

| Layer | Rule | Test |
|---|---|---|
| 1 | PATSTAT standardised name (PSN) | — |
| 2a | cleaning: NFKC (full-width CJK), accents, punctuation, legal forms of many countries | — |
| 2b | **brand key** for organisations: leading tokens up to the first distinctive one; generic and **place** tokens (≈300 Chinese cities and provinces) never form a key alone; **shared brands** (Mitsubishi, Sumitomo, Toyota, Hyundai, Murata, Nissan, Fuji, NGK…) keep two tokens; universities, institutes and persons keep the full name | course gold standard: precision 0.97, **F1 0.93 on the 2,812 names outside shared brands** (v1: F1 0.004) |
| 2c | same brand in two cities **and** co-applicants on ≥ 80% of families → one entity | 44 names merged (Envision, Geely, Haier, Yinlong…) |
| 3 | 50+ corporate groups of this sector, each with a public source (`common/groups.py`) | **blind audit** of 160 merged pairs: precision 0.90 (layer 3) and 0.74 (layer 2) before the fixes, **0.97 and 0.95 after** |

**Why we split shared brands although the gold standard merges them.** The course labels put whole keiretsu and chaebol in one group (Mitsubishi Electric + Mitsubishi Heavy + Mitsubishi Chemical). These are separately listed companies; Enel can buy or partner with Mitsubishi Electric, not with "Mitsubishi". This costs F1 on the full gold standard (0.81 instead of 0.92), and the merged version is kept as a sensitivity (CR4 changes by < 0.1 points).

**Ownership as of today**, because Enel's partner choices depend on today's owner: XJ, Pinggao and Shandong Electrical Equipment left State Grid in Sept 2021 for the new China Electrical Equipment Group (Xinhua, 25 Sept 2021); Toyota Industries (≈ 24% Toyota Motor) is kept apart from Toyota Motor; Taixing Energy Solutions = Prime Planet Energy & Solutions (Toyota's battery JV), found by the co-applicant check. Keeping XJ/Pinggao in State Grid moves CR4 by 0.3 points.

Two further audits: the **HAN check** (OECD harmonised names; 0.8% of HAN family links split by us, either our under-merges, which were fixed: GE, Fraunhofer, CEA, IFPEN, Asahi Kasei, Form Energy, or HAN errors kept apart: KAIST ≠ KIST) and the **co-applicant check** (146 organisation pairs listed for review; merged only with a public ownership source).

### Other choices

| Choice | Why | Check |
|---|---|---|
| Six measures of Liston-Heyes & Pilkington (2004), full counting | tutorial 11 §3 | fractional counting; Kendall tau between measures |
| Sensitivity of CR4/HHI to 8 variants | every modelling choice could change the verdict | CORE only, p ≥ 0.9, firms only, without state-owned, shared brands merged, pre-2021 ownership |
| **Mann-Kendall trend test** on annual HHI/CR4/Gini 2005–2023, with and without state-owned groups | "is it consolidating?" needs a test, not a picture | §3.3 |
| Entrant = first sector family in 2020–23 (all years back to 1900); "new to patenting" from the entity's first patent in any field | avoids calling a 1990s firm an entrant | §4 |
| **Acquirable** = private or listed firm | state-owned groups, universities and public bodies can only be partners | flags in every output |
| Segment growth on validated segments; CPC main groups without revised H02J symbols | the 2026 revision creates fake growth at subgroup level | §6.1 |
| PEST: Amir's 7 factors kept, **2 added** (US OBBBA foreign-entity rules for storage tax credits, 2025; Chinese export controls on battery technology, 2025, part suspended to 10 Jan 2027) | both decide whether Enel can use Chinese technology leaders | all sources re-checked on 8 Dec 2026 |

### Results for the deck

- **Concentration:** HHI 0.0246, CR4 23% in 2020–23 (v1 names: 0.0035 and 8.6%). Unconcentrated by antitrust standards, but **State Grid holds 17% of the families**. Without state-owned groups: CR4 8%, HHI 0.003. In CORE families: CR4 15%, led by the Chinese Academy of Sciences.
- **Consolidation** since 2010 (Mann-Kendall tau 0.72 for HHI, p < 0.001), **only among the state-owned groups**: without them there is no HHI trend (p = 0.49). The private field stays open.
- **Leaders:** top 20 all Chinese (grid companies, generators, CAS, universities). Acquirable leaders by volume: Toyota (with PPES), Sungrow, Huawei, CATL (×4 to ×14 on 2016–19), Siemens, GS Yuasa, Hitachi; Sumitomo Electric, Panasonic, LG and Rongke are falling.
- **Emerging players:** young Chinese specialists in gravity (China Tianying, Candela), compressed air (Bairang, XECA), flywheels (Huachi); outside China 8me nova (US) and Liva Power Management Systems (DE).
- **Where Enel can find non-Chinese partners:** the segments not led by the grid companies, i.e. flow batteries (60% Chinese; Sumitomo Electric, ESS Tech), lithium-ion (Toyota/PPES, GS Yuasa) and thermal storage (Malta, Siemens).

---

## 4 · Step 3: present value of firms

**Revised on 9 Dec 2026.** The first version scored 30 companies on 2020–2023 families. A teammate noticed that the top acquirable firms were mostly battery-cell makers, and re-reading the course material showed a larger problem: the course scores the *present* on mature patents and leaves the newest filings to Step 4. Both were fixed; the first version is archived in `analysis/step3/archive_v1_2020_23/`.

### Choices

| Choice | Why | Check |
|---|---|---|
| Four Clarivate dimensions (volume, influence, success, globalization) | kick-off slide; tutorial 40 | — |
| **Window 2015–2019** | kick-off slide: citations *within 5 years*, grants *on filings old enough to have been decided*; tutorial 40 scores 2010–2018 and *stops the window before the drop*; tutorial 50 scores the newest filings (2020–2022) for the future. In our data the grant share is 56–63% up to 2019 and then falls (25% for 2023); complete 5-year citation windows cover 99% of families to 2018, 79% in 2019, none after 2020. With 2020–23 the two axes of the quadrant would measure the same patents | windows 2014–18 and 2012–19 as variants |
| **Utility-scale perimeter** | the Step-0 classifier (precision 0.57) keeps some cells, packs and vehicle devices without grid use, which the team rulebook excludes (R02, R10); they inflated a few firms (GS Yuasa: 14% of its families in perimeter; Toyota 40%). Rule: grid, generation or stationary context in title/abstract, or a stationary-by-nature technology (flow, pumped hydro, compressed air, grid control) | Step-0 blind sample: precision 0.76 → 0.85 on its simple-random part, 95% of true positives kept, removed families truly irrelevant 3 times out of 4; team ground truth: 82% agreement with Gate U. All families as a variant (Spearman 0.88) |
| **10 acquirable firms**: 6 largest portfolios of 2015–19 + 4 largest new portfolios of 2020–22 among the others (≥ 5 families in 2015–19) | the Step 6 lecture asks for 8–10 scored firms; the quadrant needs both today's leaders and the rising firms, and the same firms on both axes (tutorial 50). State-owned groups are Enel's peers, shown as benchmarks | 20-firm set as a variant (Spearman 0.73 among the ten) |
| Influence: citations **within 5 years** ÷ mean of the same priority year × main CPC subclass; self-citations kept | the slides' basic indicator; the tutorial keeps self-citations, as the OECD does | ranking with 3- and 7-year windows: Spearman 0.94 and 0.76; without self-citations 0.99 |
| Success across offices: grants vs applications of the same office and filing year | the ten firms file at different offices with different grant rates; an EP-only rate is empty for most Chinese firms | raw share granted (0.96); EP grant rate shown |
| Weights 0.30 globalization, 0.25 volume, 0.25 influence, 0.20 success | tutorial 40 §8.4: each sector needs its own; Enel needs technology deployable in Europe and the Americas; two thirds of citing families are Chinese, so influence is not overweighted | 3 alternative schemes, each dimension dropped in turn |
| **Reciprocal Rank Fusion** as the main combination | robust to skewed indicators | ratio to the mean as a check (0.71) |
| **Uncertainty of every rank** | ranks look precise but are not | 5,000 Dirichlet weight draws (around ours, and flat) + 500 bootstrap samples of each firm's families → median rank, 90% interval, P(top 3) |
| Technology profile (RTA by segment); market cross-check (2025 BESS shipment shares) | what each firm would bring; patent value ≠ market position | — |

### Results for the deck

- **Ranking (present score, 100 = first on every indicator):** ESS Tech 85, Sumitomo Electric 82, Sungrow 76, Panasonic 74, LG 72, Toyota (with PPES) 71, Siemens 71, Huawei 70, Rongke Power 68, Lotte Chemical 66.
- **Stable at the top and bottom only:** ESS Tech and Sumitomo Electric are first or second in 98–100% of the simulations; Lotte Chemical stays last; places 4–9 overlap and form a group. Median Spearman over 17 alternative choices 0.79; lowest with the window 2014–18 (0.49), because the rising firms had very few families before 2019.
- **Two strategies of protection:** ESS Tech and Sumitomo Electric file worldwide (3.7–4.3 offices per family, half quadrilateral); Rongke and Sungrow file almost only in China, like State Grid.
- **Technologies:** half of the ten were flow-battery specialists in 2015–19 (Sumitomo Electric, Lotte Chemical, Rongke Power, ESS Tech, and LG and Panasonic in their in-perimeter work); Sungrow and Huawei work at the system level (power conversion, battery management); Siemens on thermal storage.
- **Hand-off to Step 4:** the rising firms gained share in 2020–22 (Huawei ×6, Sungrow ×2.3, Toyota ×1.7, ESS Tech ×1.4) while every present leader lost it (Lotte Chemical almost stopped): Leaders/Challengers among the flow-battery incumbents, Visionaries among the system players, to be confirmed by the future score.
- **Market vs patents:** of the ten largest BESS integrators of 2025 only Sungrow and Huawei are among our ten; Tesla has 6 in-perimeter families in 2015–19 and none in 2020–22. The present score identifies technology owners; market leaders that patent little must be judged on market evidence (Step 6).

---

## 5 · Limits (all steps)

- The sector is the Step-0 classifier's selection (AI-assisted, validated on blind samples): counts are estimates, not a census.
- Rule-based segments are reliable for the large segments; read the small ones (non-lithium, supercapacitors, pumped hydro) as indicative.
- Influence is dominated by Chinese examiner citations (80% of citing families are Chinese): it measures influence within a China-dominated field.
- Concentration is inventive concentration (share of families), not market share.
- Blind validations were judged by an independent AI reviewer that did not write the rules (no human annotation for Steps 1–3); recall of the segments was measured on the sample used to tune them, so it is slightly optimistic.

- Step 3's utility-scale perimeter is a text rule: safe (the families it removes are mostly real classifier errors) but partial (it leaves most hard false positives).
- Huawei and Sungrow have small 2015–19 portfolios: their present score is uncertain; their weight in the story comes from Step 4.

## 6 · Reproduce

1. On EPO TIP run `analysis/tip/01_tip_extract_s23.py`, `01b_tip_extract_s23_xi.py`, `tip_extract_s23_citing.py`, `tip_extract_s1.py`; download the exports into `analysis/data_private/` (with `step0_primary_min.csv.gz` from Step 0).
2. Run the notebooks in order: step1 → step2 → step3 (each about one minute; pure pandas).
3. `python analysis/common/validate_segments.py` and `validate_perimeter.py` re-score the segment rules and the Step 3 perimeter on the blind samples (private, they contain abstracts).

## References

Arundel (2001), *Research Policy* 30(4): 611–624 · Cohen, Nelson & Walsh (2000), NBER WP 7552 · Dang & Motohashi (2015), *China Economic Review* 35: 137–155 · Ernst (1998) · Guellec & van Pottelsberghe (2000) · Hall, Jaffe & Trajtenberg (2001, NBER WP 8498; 2005, *RAND Journal of Economics*) · Harhoff, Scherer & Vopel (2003), *Research Policy* · IEA & EPO (2020), *Innovation in batteries and electricity storage* · Liston-Heyes & Pilkington (2004) · PEST sources in [`analysis/step2/PEST.md`](../analysis/step2/PEST.md) · Market shares: Benchmark Mineral Intelligence via Electrek (2026); Wood Mackenzie (2026) press release.
