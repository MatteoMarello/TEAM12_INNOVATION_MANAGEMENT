# Data

Public repository → **IDs, labels, scores and CPC codes only. No titles or abstracts.**
PATSTAT texts come from EPO TIP; the TIP Terms of Use (Art. 4) restrict their use outside the platform, so the full dataset with texts is shared only inside the team.

| File | Content |
|---|---|
| `prod_classifications_no_text.csv.gz` | All 159,187 PROD families: `final_label`, `include_in_primary`, `p_core/p_enabling/p_irrelevant/p_relevant`, `needs_human_review`, `review_reasons`, `decision_source`, `qa_stratum`, `scope_risk`, `retrieval_routes`, `family_earliest_filing_year`, `cpc_codes`, `dani_selected` |
| `prod_core_enabling_primary_ids.csv` | The 57,283 families of the primary CORE + ENABLING set |
| `blind250_labels_and_predictions.csv` | Blind sample: human label + prediction of every method (ours, Dani, Luca, Luca-oracle), Luca's similarity scores and exclusion flags |
| `TEAM12_PROD_ALL_IDS.csv` | The 58,858 family IDs of the original V2 base |
| `retrieval_spec.json` | CPC / keyword retrieval routes (union of the team's criteria) |
| `ASTRA_V4_original.txt`, `qwen_policy.txt` | Label policy (CORE / ENABLING / IRRELEVANT) and the Qwen prompt version of it |
| `TEAM12_PROD_AUDIT_SUMMARY.json` | Earlier PROD audit summary |

**Columns:** `final_label` ∈ {CORE, ENABLING, IRRELEVANT, empty = pending: no title and no abstract}. `include_in_primary` = False for relevant S1 heat-only families with `p_relevant` < 0.917 (kept, flagged). `p_relevant` = `p_core + p_enabling` after temperature scaling; relevance threshold 0.211.

**Private inputs** (not here, needed to re-run training/eval): `teacher_verified_4070.csv`, `human_reference_300.csv`, `test_original_texts.csv`, `PROD_TEXTS_PRIVATE.csv.xz`.
