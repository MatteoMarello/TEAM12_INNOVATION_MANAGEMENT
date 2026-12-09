# Step 2 · Competitive landscape

**Notebook:** [`02_step2_competitive_landscape.ipynb`](02_step2_competitive_landscape.ipynb) · module: [`s2v2.py`](s2v2.py) · PEST: [`PEST.md`](PEST.md) · based on Amir's Step 2, corrected

| Question | Answer |
|---|---|
| Who is the applicant? | Names merged into corporate groups: F1 0.93 on the course gold standard, precision 0.96 on a blind audit of 160 pairs |
| How concentrated? | HHI 0.0246, CR4 23%; **State Grid holds 17%** of 2020–23 families. Without state-owned groups: CR4 8% |
| Consolidating? | Yes since 2010 (Mann-Kendall p < 0.001), **but only among the state-owned groups** |
| Leaders and entrants | Top 20 all Chinese (grid, generators, CAS, universities). Acquirable leaders: Toyota/PPES, Sungrow, Huawei, CATL. Young firms in gravity, compressed air, flywheels |
| Non-Chinese partners? | In flow batteries (Sumitomo Electric, ESS Tech), lithium-ion (Toyota/PPES, GS Yuasa), thermal (Malta, Siemens) |
| PEST | Amir's 7 factors + US foreign-entity rules for storage tax credits + Chinese export controls on battery technology |

![Segment growth](outputs/6_2_segment_growth_map.png)
![Concentration over time](outputs/3_3_concentration_rolling.png)

**What changed from the first version:** names merged by group instead of only dropping legal forms (State Grid was split over 1,100+ names); countries reconstructed; window 2020–2023; growth measured on validated segments (the 2026 H02J revision distorted CPC subgroups); sensitivity tests, trend test, emerging players, segment leaders; two PEST factors added.
