# Team 12 — Step 0 V2 evaluation report

Scope: utility-scale electricity energy storage patents for Enel. The unit is the DOCDB family. The label policy is unchanged (ASTRA V4: Gate S + Gate U → CORE / ENABLING / IRRELEVANT).
Run dates: 3–4 Dec 2026. Retrieval ran on EPO TIP (PATSTAT **PROD**, checked to be PROD and not TEST). Training and inference ran on free GPUs: Colab T4 for model selection, and a Kaggle 2×T4 session for the final run, 00:22–02:47 UTC. No paid API or paid compute was used.

**Status of the results.** Labels are AI-assisted; their accuracy on PROD was measured on a blind annotated sample of 250 families (section 6b). Two kinds of numbers appear below. "Agreement with the teacher" means agreement with another model (Qwen, or the GPT/Claude/Codex labels behind the 4,070 historical cases). "Human reference" means the 300 cases the team reviewed by hand. Only human labels measure accuracy: ref300 covers the old V2 population, the blind sample (6b) covers PROD.

---

## 1. Retrieval (PATSTAT PROD)

The retrieval is the union of our V2 criteria and the teammates' criteria. There are no blanket exclusions: heat storage, for example, stays in the candidate set and is decided by the classifier. The exact SQL is in `tip_retrieval_v2.py`, and the per-route counts are in `manifests/prod_texts_manifest.json`.

| | families |
|---|---|
| Candidates (union) | **159,187** |
| Route: direct storage CPC/keywords | 105,765 |
| Route: broad ∧ grid | 50,860 |
| Route: title keywords / abstract keywords | 16,693 / 26,925 |
| Already in the original V2 base | 58,858 |
| New in the expansion | 100,329 |
| Missing abstract / missing title and abstract / no CPC | 1,096 / 137 / 3,181 |

Continuity check: 12 of the 13 families that existed only in TEST were found again in PROD under new numbers. Only 84229965 was not retrieved.

## 2. Student models (on the 4,070 historical labels)

Setup: grouped and stratified split, so the same family never sits on both sides. The **300 human-reviewed cases are held out** from training. They are split into ref_dev (150) and ref_test (150). ref_test is never used for a decision.

5-fold CV on the development part (n = 3,073; teacher labels):

| Model | acc | macro-F1 | binary F1 (relevant vs not) |
|---|---|---|---|
| TF-IDF + CPC + logistic regression | .739 | .731 | .784 |
| Frozen PatentSBERTa + LR | .712 | .702 | .770 |
| **Fine-tuned PatentSBERTa (+ CPC tokens)** | **.786** | **.766** | **.829** (P .800, R .860) |
| Teammates' rule (Dani, same IDs) | – | – | P ≈ .77, R ≈ .44 |

Paired bootstrap of fine-tuned vs TF-IDF: binary F1 +0.045 [0.031, 0.059], macro-F1 +0.035 [0.018, 0.053]. The fine-tuned model was chosen. The relevance threshold is set where recall against the teacher labels reaches 0.95 on the calibration split, because missing relevant patents costs more than reviewing extra ones. Calibration uses temperature scaling, with T = 1.50.

## 3. Local LLM (Qwen) as teacher: what was measured and kept

| Variant | Result | Decision |
|---|---|---|
| Qwen3-4B generative JSON reviewer (original `review.py` style) | ref300 acc .496, binary recall .42, 3.96 s/case, 15% invalid JSON | **Rejected** |
| Qwen2.5-7B 4-bit, logit read-out | worse than Qwen3-4B on ref_dev | Rejected |
| Qwen3-8B 4-bit | out of memory on a T4 | Dropped |
| **Qwen3-4B-Instruct-2507, logit read-out, 9 few-shot, shared-prefix KV cache, class bias fitted on ref_dev** | ref_test acc ≈ .70, binary F1 ≈ .80; **0.33 s/case** on a T4 | Used as the active-learning teacher. Only labels with confidence ≥ 0.9 are accepted |

Qwen is therefore a **teacher of moderate quality**. Its labels serve to adapt the student to the new PROD population, and they are never reported as ground truth. One systematic weakness: Qwen rarely assigns ENABLING. On the 402 PROD cases it reviewed, 62 of the 78 that the student called ENABLING became IRRELEVANT under Qwen. Overall student–Qwen agreement there is .80 binary and .77 for three classes. ENABLING is the boundary where human review matters most.

## 4. Distribution shift and active learning

The first student (v1) **over-predicted** relevance on new strata it had never seen. In S1, new heat-storage families with no electrical CPC, it marked 48–58% as relevant, while the teacher marked about 3%. We added no exclusion rule. Instead we ran domain adaptation with active learning:

- Pool of 40k PROD families, a fixed **probe** of 8k, and a fixed **PRODEVAL** set of 600 (100 per stratum, S1–S6). None of these sets is ever trained on.
- Each round selects 400 families by uncertainty, entropy, OOD score and rare CPC, then applies KMeans diversity so that Qwen does not see near-duplicates. Qwen labels them, labels with confidence ≥ 0.9 are kept (344–385 per round), and the student is retrained from the base encoder on all accepted labels.
- The adoption rule was **fixed before seeing results**. A round is eligible if, against round 0, teacher-calibration binary F1 drops by at most 0.01, and ref_dev macro-F1 and ref_dev binary recall each drop by at most 0.02. Among eligible rounds the one with the highest PRODEVAL agreement wins.

| Round | PRODEVAL agreement with Qwen (weighted) | Probe routed to review | ref_dev mF1 / R | **ref_test (human)** acc / mF1 / P / R / F1 | Teacher-cal F1 (AI) |
|---|---|---|---|---|---|
| 0 (v2, no AL) | .805 | 65.1% | .711 / .869 | .780 / .766 / .778 / .928 / **.846** | .833 |
| **1 (adopted)** | **.825** | 64.9% | .718 / .881 | .740 / .740 / .745 / .916 / **.822** | .845 |
| 2 | .837 | 64.4% | .679 ✗ / .881 | .747 / .757 / .738 / .916 / .817 | .832 |
| 3 | .834 | 60.6% | .731 / .845 ✗ | .760 / .741 / .773 / .904 / .833 | .849 |

(v1, Colab, for reference: PRODEVAL agreement .726, probe routed 73.0%.)

How to read the table:
- Adaptation raised agreement with the teacher on the new population from .805 to .825–.837. S1 over-prediction dropped from 48–58% (v1) to 1–10%, with no hand-made exclusion.
- Rounds 2 and 3 failed the pre-registered rule on ref_dev (macro-F1 −0.032 and binary recall −0.024), so the rule adopted **round 1**.
- **On ref_test, the human check, round 1 is not better than round 0** (F1 .822 vs .846). That gap is about 3–4 cases out of 150, well within noise. In other words, the human reference neither confirms nor refutes the gain on the old population. The gain shows up only on PROD, and only as agreement with Qwen.
- Routing workload fell only a little (65% → 61% of the probe). Adaptation reduces errors on the new strata far more than it reduces review volume.

## 5. Final PROD classification (adopted model: round 1)

| | families |
|---|---|
| Total classified | 159,187 |
| CORE / ENABLING / IRRELEVANT | 19,730 / 39,825 / 99,495 |
| Pending, with no title and no abstract | 137 |
| **Primary relevant set (CORE + ENABLING)** | **57,283** (17,975 CORE) |
| Relevant but kept out of primary (S1 heat-only, p_rel < 0.917) | 2,272, kept in `…_ALL_PROVISIONAL` and flagged for review |
| Relevant families that only the expansion found | 20,977 |
| Label reused from earlier verified work (identical text + CPC) | 1,293 |
| Checked by Qwen | 402 |
| Flagged by at least one routing rule | 123,455 (77.6%) |
| **Prioritised human-review queue** | **2,445** |

Relevant families by stratum: S6 original base 38,578 / 58,858; S3 new direct 6,738 / 15,279; S5 keyword only 4,768 / 10,706; S2 storage + renewables 3,598 / 14,978; S4 broad ∧ grid 3,541 / 35,407; S1 heat-only 2,332 / 23,959 (60 in primary).

Primary relevant families by filing year rise steeply: 2,924 in 2020, 5,211 in 2022, 8,970 in 2024, and 8,347 in 2025, a partial year because of publication lag.

The routing flags are deliberately broad (uncertain band, disagreement between models, OOD, rare CPC, non-English, missing abstract, disagreement with the teammates' rule). They mark where the model is weakest; they are not errors. The 2,445-case queue is the part worth spending human time on.

## 6. Comparison with the teammates' method

The teammates' Step 0 rule was re-implemented with its constants and anchors copied unchanged from `step0_dani.ipynb` (`dani_baseline.py`, `dani_constants.py`), then applied to the same IDs.

| | Precision | Recall |
|---|---|---|
| Teammates' rule, human ref300 | .793 | .437 |
| Our v1 student @ 0.165, human ref300 | .744 | .904 |
| Adopted student, ref_test (150) | .745 | .916 |

On PROD the teammates' rule selects 24,255 families. We classify 19,125 of them (79%) as relevant, and we add 40,430 relevant families that their rule does not select. Their rule is more precise, but it misses more than half of the relevant patents in the human sample. The trade-off favours recall for a landscape whose purpose is not to miss emerging technologies. Both methods were scored against the same human labels and on the same IDs, so the comparison is like for like.

## 6b. Blind PROD evaluation (added 4 Dec 2026)

250 PROD families were annotated blind (no predictions shown): 150 simple random + 100 targeted hard cases. The teammates' methods were re-applied with their verbatim constants/models (Dani: tiered rule + PatentSBERTa anchors, T2 0.60/0.075; Luca: CPC/keyword retrieval + CPC/domain exclusions + `graziasveva93/sbert-adapt-ub` anchors, thresholds chosen by his own procedure on the team's ref300 → sim 0.55, margin 0.0; plus an oracle threshold chosen on the random sample itself as an upper bound). Script: `evaluation/eval_blind.py`; output: `results/blind_eval_metrics.json`.

Random 150 (unbiased for PROD; human prevalence 0.42 [0.34, 0.50] ⇒ ≈ 67k relevant families in PROD [54k, 80k]):

| Method | P | R | F1 | acc |
|---|---|---|---|---|
| **Ours, final label** | .724 | **.667** | **.694** | .753 |
| Ours, primary set | .764 | .667 | .712 | .773 |
| Dani rule | **.900** | .286 | .434 | .687 |
| Luca anchors (ref300 thresholds) | .562 | .571 | .567 | .633 |
| Luca anchors (oracle thresholds) | .636 | .556 | .593 | .680 |

Paired bootstrap (5,000), F1 difference ours − other: Dani +.26 [.12, .40]; Luca +.13 [.02, .23]; Luca-oracle +.10 [−.01, .21]. Recall difference vs Dani +.38 [.25, .52]. Ours 3-class: acc .733, macro-F1 .674. Targeted 100: F1 ours .654, Dani .175, Luca .547.

Loss analysis (114 relevant in all 250): hard rules remove 32 (Dani: CPC 11, regex 7, no-English 1, no storage word 13) and 15 (Luca: CPC 2, regex 13) before any model; thresholds lose 59 / 37 / 37 (Dani / Luca / ours). All 37 of our misses have p_rel 0.09–0.21 (threshold 0.211); 28 were already flagged. At the pre-computed lower edge of the uncertainty band (0.153): random150 P .742 R .730 F1 .736 (diagnostic only; not used to change the delivered labels).

Recall on PROD (.67) is lower than on the old-population ref_test (.92): the annotated PROD sample is more inclusive than the AI teacher labels the threshold was calibrated on.

## 7. Limitations (please read before using the numbers)

1. PROD validation rests on one blind sample of 250 (section 6b); confidence intervals are wide.
2. The 4,070 training labels come from other AIs, so the student learns their noise as well.
3. ref300 is small (150 + 150) and drawn from the old V2 population. It was also used to fit Qwen's class bias (ref_dev only), so ref_dev is not independent. ref_test is.
4. Agreement with Qwen measures consistency between two models, not correctness. Qwen under-uses ENABLING.
5. The S1 heat-only rule (kept out of primary unless p_rel ≥ 0.917) is a conservative choice for the primary set. Those families are not deleted; they remain in the full file and in the review queue.

## 8. Compute and cost

- TIP: retrieval and extraction, CPU only.
- Kaggle 2×T4 (free): full pipeline in about 2 h 25 min. That covers retraining, PROD inference (fine-tuned student about 123 rows/s, 159k rows in about 22 min), 3 active-learning rounds (Qwen 0.33 s/case, peak VRAM 12.6 GB), the final inference, and the exports.
- Cost: €0.

## 9. Data-use note

The EPO TIP Terms of Use (v. March 2024, Art. 4(e)/(f)) restrict processing of TIP data outside the platform. Matteo stated that the team holds **written authorization** to process these data outside TIP, including in Colab and Kaggle, for this academic project. I have not seen that document. Patent texts are kept in private storage only (`D:\TEAM12`, a private Kaggle dataset, and runtimes that have been deleted) and must not be published.
