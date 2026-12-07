# Erratum

**Thesis:** *Can LLMs Beat BERT in Biomedical Information Extraction? Evaluating Prompting and Fine-Tuning Strategies for NER and Classification*, Master's thesis, University of Zurich, submitted 1 December 2025.
**Author:** Vera Lara Bernhard · **Date of erratum:** 7 December 2026

## 1. What was wrong

The BERT baselines used in the thesis came from the PsyNamic project (Section 5.1). Two errors in how they were trained and selected came to light during peer review of the related PsyNamic manuscript:

1. **Validation set = test set for five tasks.** Because of a variable rename in the splitting code (PsyNamic commit `932e0c9`, July 2024), the validation split of *Relevance*, *Data Collection*, *Data Type*, *Number of Participants* and *Sex of Participants* was a copy of the test split. Checkpoint selection (early stopping on validation loss) therefore saw the test data for these tasks. Training data never overlapped with test data.
2. **Variant selection on the test set.** For all 19 tasks, the BERT variant was chosen by its **test** score, not its validation score. As a result, every reported BERT score was optimistically biased.

## 2. What was done

All BERT baselines were retrained under one protocol: 5 variants × 19 tasks, on the original train splits and **unchanged test splits** (verified by checksum). The five affected tasks got corrected, disjoint validation splits. Checkpoint and variant were chosen on validation (weighted F1; NER: F1 BIO-strict), and the test set was used once. Evaluation is the same as in the thesis (multi-label threshold 0.5, 1,000 bootstrap resamples).

**All LLM results (zero-shot, few-shot, IFT, LST) are unchanged.** The test sets are identical and no LLM used validation data, so only the BERT entries of each comparison change. All tables and figures that contain BERT were recomputed from the same result files with the thesis evaluation and plotting code.

## 3. Corrected tables

### Table 6.1 (zero-shot, weighted F1): BERT column

| Task | Thesis | Corrected [95% CI] | Selected variant |
|---|---|---|---|
| Relevance | 0.91 | 0.89 [0.87–0.92] | BioLinkBERT |
| Study Type | 0.87 | 0.88 [0.80–0.94] | BiomedBERT-abstract |
| Data Type | 0.79 | 0.71 [0.61–0.80] | BioLinkBERT |
| Data Collection | 0.89 | 0.90 [0.83–0.95] | ClinicalBERT |
| Number of Participants | 0.92 | 0.83 [0.75–0.90] | BiomedBERT-abstract |
| Sex of Participants | 0.94 | 0.95 [0.88–0.98] | BioLinkBERT |
| Study Conclusion | 0.79 | 0.79 [0.70–0.86] | BioLinkBERT |
| Study Purpose | 0.81 | 0.80 [0.75–0.86] | BiomedBERT-abstract |
| Study Control | 0.75 | 0.74 [0.65–0.81] | BiomedBERT-abstract |
| Age of Participants | 0.93 | 0.92 [0.84–0.96] | BioBERT |
| Substances | 0.87 | 0.89 [0.83–0.93] | BiomedBERT-abstract |
| Application Form | 0.85 | 0.82 [0.71–0.90] | BiomedBERT-abstract |
| Regimen | 0.73 | 0.71 [0.60–0.79] | BioBERT |
| Setting | 0.87 | 0.85 [0.76–0.91] | BioBERT |
| Substance Naivety | 0.86 | 0.87 [0.79–0.92] | BioLinkBERT |
| Condition | 0.93 | 0.89 [0.83–0.94] | SciBERT |
| Outcome | 0.80 | 0.83 [0.78–0.88] | BioLinkBERT |
| Clinical Trial Phase | 0.79 | 0.76 [0.64–0.83] | SciBERT |
| **Overall rank** | 1.5 | 1.5 | |

**Overall rank of the other models** (Table 6.1, last row): GPT-4o 2.6 → **2.4**, MedGemma 3.7 → **3.6**, Gemma-3 5.3 → **5.4**, GPT-4o-mini 5.7 → **5.8**. All other ranks are unchanged.

### Table 6.3 (few-shot, F1 × 100)

The BERT column takes the corrected values of Table 6.1 × 100. **Best Shot Rank:** BERT 1.8 and GPT-4o 1.9 are unchanged; MedGemma 3.7 → **3.6**, Me-LLaMA-70B 7.1 → **7.2**. All other ranks are unchanged.

### Tables 6.2 and 6.4 (NER): BERT row

The selected NER variant is now SciBERT (was BiomedBERT-abstract). Table 6.4 takes the same BERT values as Table 6.2. BERT keeps overall rank 1.

| Entity type | Metric | Thesis | Corrected [95% CI] |
|---|---|---|---|
| Overall | F1 BIO-strict | 0.78 | 0.70 [0.62–0.77] |
| | F1 BIO-partial | 0.78 | 0.75 [0.70–0.81] |
| | F1 Strict | 0.80 | 0.76 [0.68–0.83] |
| Application Area | F1 BIO-strict | 0.75 | 0.72 [0.63–0.79] |
| | F1 BIO-partial | 0.75 | 0.74 [0.67–0.81] |
| | F1 Strict | 0.77 | 0.76 [0.67–0.85] |
| Dosage | F1 BIO-strict | 0.84 | 0.67 [0.51–0.82] |
| | F1 BIO-partial | 0.84 | 0.75 [0.67–0.84] |
| | F1 Strict | 0.86 | 0.74 [0.63–0.85] |

**NER error analysis of BERT** (Figures 6.3, 6.7 and 6.11): correct 160 → 148, spurious 44 → 58, missed 25 → 27, incorrect 11 → 21.

## 4. Corrected figures

Each figure below replaces the thesis figure of the same number. Only the BERT entries differ. Figures 6.5, 6.6 and 6.13 and Appendix C.1.2 do not contain BERT and are unchanged.

**Figure 6.1**

![Figure 6.1](zero_shot/overall_performance_boxplot.png)

**Figure 6.2**

![Figure 6.2](zero_shot/ner/overall_ner_performance_barplot_f1_precision_recall.png)

**Figure 6.3**

![Figure 6.3](zero_shot/ner/overall_ner_error_analysis.png)

**Figure 6.4**

![Figure 6.4](few_shot/overall_class_parallel_plot.png)

**Figure 6.7**

![Figure 6.7](few_shot/overall_ner_error_analysis.png)

**Figure 6.8**

![Figure 6.8](finetuning/ift_boxplot_performance.png)

**Figure 6.9**

![Figure 6.9](finetuning/ift_class_performance.png)

**Figure 6.10** (left: F1 BIO-strict, right: F1 Strict)

![Figure 6.10, F1 BIO-strict](finetuning/ift_ner_performance.png) ![Figure 6.10, F1 Strict](finetuning/ift_ner_performance_f1_overall.png)

**Figure 6.11**

![Figure 6.11](finetuning/ift_ner_error_analysis.png)

**Figure 6.12**

![Figure 6.12](finetuning/model_size_performance.png)

**Appendix B.1.2** (zero-shot, per classification task): `zero_shot/<task>/performance_plot.png`, one file per task.

**Appendix C.1.1** (few-shot, per classification task): `few_shot/<task>/performance_plot.png`, one file per task.

**Appendix C.2** (few-shot NER): `few_shot/ner/ner_performance_plot.png` (F1 BIO-strict) and `few_shot/ner/ner_performance_plot_f1_overall.png` (F1 Strict). These two use the current layout of the plotting function (legend outside the plot), so they are wider than in the thesis.

## 5. Effect on the claims

The "same rule" notes give the count that the stated rule yields on the original numbers, where it differs from the number printed in the thesis.

| Thesis statement (section) | Corrected | Verdict |
|---|---|---|
| Zero-shot: BERT has the best overall rank (1.5); GPT-4o 2.6, MedGemma 3.7 (6.1.1) | BERT 1.5; GPT-4o 2.4, MedGemma 3.6; order of all models unchanged | holds |
| BERT median F1 0.87; mean gap to the best LLM 0.10, up to 0.35 (Data Collection) (6.1.1) | median 0.84; mean gap 0.08, up to 0.36 (Data Collection) | holds, smaller margin |
| BERT shows the smallest variability, most tasks between 0.8 and 0.9 (6.1.1) | 10 of 18 tasks between 0.80 and 0.90 (range 0.71–0.95); still the smallest spread of all models | holds |
| BERT outperforms all LLMs in 15 of 18 tasks (6.1.1) | 13 of 18 | update |
| "Strong evidence" (CIs not or only marginally overlapping) in 9 of these tasks (6.1.1) | 3 tasks without CI overlap (Data Collection, Relevance, Study Type), 1 with marginal overlap (Application Form). Same rule: 5 + 1 | weaker |
| GPT-4o matches BERT in about 1/3 of the tasks (6.1.1, 7) | GPT-4o within 5 points of BERT or ahead in 6 of 18 tasks, as before | holds |
| GPT-4o surpasses BERT in 3 tasks (Study Purpose, Substances, Outcome) (6.1.1) | 5 tasks: also Regimen and Setting; all CIs overlap | update |
| NER zero-shot: BERT ahead of the best LLM by 45 (F1 BIO-strict) / 39 (F1 Strict) points; CIs do not overlap (6.1.2, 7) | 37 / 35 points; CIs still do not overlap | holds |
| NER: spurious entities are also BERT's most frequent error type (6.1.2) | still (58 spurious, 27 missed, 21 incorrect) | holds |
| NER: F1 BIO-strict and F1 BIO-partial differ by at most about one point (6.1.2) | BERT is now an exception: 0.70 vs 0.75 | update (BERT only) |
| Few-shot: BERT average rank 1.8, GPT-4o 1.9 (6.2.1) | 1.8 vs 1.9 | holds |
| Few-shot: similar performance (overlapping CIs) in 11 tasks (6.2.1); LLMs reach BERT level in 11 of 18 tasks (7) | CIs of BERT and the best few-shot LLM overlap in 16 of 18 tasks (all except Relevance and Data Collection). Same rule: 15 | update |
| Few-shot: LLMs appear to outperform BERT in 5 tasks (6.2.1) | the same 5 tasks (Outcome, Regimen, Setting, Study Purpose, Substances) | holds |
| Few-shot: LLMs clearly surpass BERT only on Outcome (6.2.1); exceed BERT in one task (7) | no task. Outcome: MedGemma 0.87 vs BERT 0.83, CIs overlap. Largest LLM lead: Regimen (GPT-4o 0.79 vs 0.71, CIs overlap) | update |
| Few-shot: gap > 10 points in favour of BERT on Relevance, Study Type, Data Type, Data Collection, Number of Participants, Application Form (6.2.1) | 3 tasks: Data Collection (18 points), Study Type (13), Relevance (10) | update |
| Few-shot NER: MedGemma 34 (F1 BIO-strict) / 33 (F1 Strict) points behind BERT (6.2.2, 7) | 26 / 28 points | holds |
| IFT comparable to BERT in 15 of 18 tasks; BERT higher on Data Type, Number of Participants, Study Type (6.3.1) | BERT ahead of IFT in 8 of 18 tasks (was 11). BERT is more than 10 points ahead only on Study Type (0.88 vs 0.74); Data Type 0.71 vs 0.67, Number of Participants 0.83 vs 0.82. So IFT is within 10 points of BERT or ahead in 17 of 18 tasks (was 15); the CIs overlap in all 18 | holds, stronger |
| NER: LST is the best LLM approach, 15 (F1 BIO-strict) / 11 (F1 Strict) points behind BERT (6.3.2); "11–15 F1 points" (7) | 7 / 7 points (LST 0.63 / 0.69 vs BERT 0.70 / 0.76) | holds, smaller gap |

**Overall conclusion.** The main findings and the abstract hold: BERT beats prompted LLMs, instruction fine-tuning brings Llama-3.1-8B to BERT level in classification, and BERT stays best for NER. All the margins in BERT's favour are smaller than reported.

## 6. Further corrections

- **Section 4.3 / Table 4.1:** the "80/10/10" split described in the thesis did not hold for the five tasks above (validation = test). Corrected split sizes are unchanged, except Relevance validation: 565 → 564, so the Relevance dataset has 5,642 samples, not 5,643.
- **Appendix A.3 (Figures A.2 and A.3):** the validation panels of Relevance, Data Collection, Number of Participants and Sex of Participants showed the test split. The corrected validation splits differ by 1–2 samples per label: `data/analysis_plots/<task>_label_distribution.png`. Data Type is unchanged (same label counts).
- **Section 5.1:** the variant list is wrong. Trained were BioBERT, PubMedBERT, BiomedBERT-abstract, SciBERT, BioLinkBERT and **ClinicalBERT**; the full-text BiomedBERT was not used. PubMedBERT and BiomedBERT-abstract are the same model (renamed on Hugging Face), so there were five distinct variants. Variants were selected on the test set (see Section 1), not on validation.
- **Section 5.2.4:** "no input instance is ever used both as an in-context example and as an input sample" is inaccurate. The in-context examples come from the test split and are themselves evaluated. When an example would appear in its own prompt, it is replaced by the next pre-selected example. So the example set is not entirely fixed per task.
- **Section 5.4:** the original BERT confidence intervals used 9,999 BCa bootstrap resamples, not 1,000 as stated. The corrected BERT values above use 1,000.
- **Training code:** the retraining also fixed two errors in the original BERT runs: the learning-rate warm-up was computed over ~80% of training instead of 10%, and in NER, labels were shifted against tokens after the first chunk of long abstracts (about 1 in 6). In addition, one test abstract (ID 2675) was scored with empty text in the original NER evaluation of BERT.

## 7. Where to find the data

In this repository:

- **Corrected BERT results:** predictions and scores in `bert_baseline/`, and the BERT entries of `zero_shot/*/performance_reports.json` (few-shot NER: `few_shot/ner/ner_performance_report.json`).
- **Corrected figures:** the files listed in Sections 4 and 6.
- **Original files:** in the `archive_submission_v1/` folders; the original validation splits are in `data/archive_submission_v1/`. The state before the correction, including the original figures, is tagged `submission-v1`.

*Note:* the PsyNamic manuscript and web application use a different setup (tuned thresholds for multi-label tasks, NER variant selected on Dosage), so their BERT numbers differ slightly from those above.
