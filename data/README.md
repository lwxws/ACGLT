# Study data

## Length-matched reference panel

[`matched_3010.csv`](matched_3010.csv) contains the reference sequences used in the revised composition and overlap analyses. The full panel has the same number of antioxidant and background peptides at each length from 2 to 20 residues.

| Partition | Antioxidant | Background | Total |
| --- | ---: | ---: | ---: |
| Development | 1,205 | 1,203 | 2,408 |
| Test | 300 | 302 | 602 |
| Complete matched dataset | 1,505 | 1,505 | 3,010 |

The source sequences come from the [AOPP repository](https://github.com/lwxws/AOPP). We read `Total-train.fasta` followed by `Total-test.fasta` and kept the first occurrence of each sequence. For the revised analyses, we sampled two antioxidant dipeptides (HH and KY) and one antioxidant tripeptide (EPE) from the development partition for exclusion. Sampling used the original record order and a single NumPy PCG64 generator with seed 42, drawing without replacement within each length in that order. All test peptides were retained.

The `sequence` column uses one-letter codes. The `label` is 1 for antioxidant and 0 for background. The `partition` records the source development or test assignment, and `length` counts residues. The `record_id` is the FASTA identifier. The zero-based `archive_index` refers to the deduplicated source before length matching, so gaps are expected.

## Ranked black bean peptide library

[`black_bean_peptide_library_1086.csv`](black_bean_peptide_library_1086.csv) contains all 1,086 unique peptide sequences identified by LC–MS/MS and ranked for screening in Fig. 4A. The row order and values come from the archived screening output used for Table S5 and Table S6.

| Column | Definition |
| --- | --- |
| `sequence` | Peptide sequence in one-letter amino acid notation |
| `rank` | Original screening rank, with 1 denoting the highest score |
| `rank_fraction` | Original rank divided by 1,086 |
| `peptide_length` | Number of amino acid residues |
| `classifier_score` | Archived score from the checkpoint used to rank the black bean library |

Join the ranked library to the experimental panel by peptide sequence.

## Measured activities and out-of-fold predictions

[Download the workbook](peptide_DPPH_ABTS.xlsx) to inspect the 95 synthesised peptides and the full regression model results. The workbook contains 190 measured assay means and 950 out-of-fold (OOF) predictions. It supersedes the six-peptide example and the three regression summary CSV files.

### Sheet 1 · 肽段与预测

| Assay | Excel table | Data rows | Sequence | Measured activity (%) | OOF predictions (%) for repeats 1–5 | Mean OOF prediction (%) |
| --- | --- | --- | --- | --- | --- | --- |
| DPPH | `Full_DPPH` | 5–99 | B | C | D–H | I |
| ABTS | `Full_ABTS` | 103–197 | B | C | D–H | I |

Column I is hidden in the supplied workbook. Each repeat provides one held-out prediction per peptide from five-fold cross-validation. The measured values are the assay means used for modelling, including negative apparent scavenging values. The two source entries for LFVPPQ are represented by one mean per assay. The workbook contains no individual experimental replicate readings or fold assignments.

### Sheet 2 · 评价指标与SD

Row 5 reports DPPH and row 6 reports ABTS. RMSE and MAE are in percentage points (pp).

- **Full model in Table S2 (D–F).** Average the five OOF predictions for each peptide, then calculate R², RMSE and MAE against the 95 measured activities. The resulting R² values are 0.80150 for DPPH and 0.83355 for ABTS.
- **Between-repeat SD in Table S2 (G–I).** Calculate each metric separately for each repeat across all 95 peptides, then take its sample standard deviation across the five repeats (divisor 4). These cells display the repeat mean and SD together.
- **Calculation details.** Unhide J–AD to inspect the five values for R² (J–N), RMSE (O–S) and MAE (T–X) and the corresponding means and SDs (Y–AD).

## Table S5C sequence overlap

[`table_s5_sequence_overlap.csv`](table_s5_sequence_overlap.csv) reports exact matches and cumulative identity counts for the 1,086-peptide black bean library and the 95 synthesised peptides. Each query contributes at most once to a threshold count, based on its maximum global identity against the indicated reference set. The thresholds ≥90%, ≥80%, and ≥70% include exact matches. Identity is the number of exact matches divided by the number of full alignment columns, using the scoring rule in [`sequence_identity.py`](../sequence_identity.py).

The two reference sets are the 2,408 rows with `partition` equal to `development` and the complete 3,010-row matched dataset. Exact-match class columns refer to the reference labels. The library contained 11 exact matches to the development subset and 14 to the complete panel. None of the 95 synthesised peptides matched either reference exactly.

## Table S5D score–activity associations

[`table_s5_activity_correlations.csv`](table_s5_activity_correlations.csv) uses the original full-library screening scores and the final experimental DPPH and ABTS activities used for regression. We applied each identity filter separately to all 95 synthesised peptides. Requiring maximum identity below 70% to the matched development subset retained 77 peptides. Applying the same threshold to the complete matched dataset retained 72. The filters compare sequences against the matched reference panel. They do not establish that peptides were held out when the screening model was trained. P values are two-sided and unadjusted. These associations describe the selected, experimentally measured panel.

The final three columns give sums of squared centred ranks for scores and assay activity, and their centred cross-product. Ranks are calculated within each subset, with average ranks for ties. They allow direct numerical verification of Spearman's ρ as `centered_rank_cross_product / sqrt(score_rank_ss * activity_rank_ss)`. The reported P values use a Student t approximation with `n - 2` degrees of freedom and statistic `rho * sqrt((n - 2) / (1 - rho**2))`. This release provides aggregate counts and rank statistics for Table S5.
