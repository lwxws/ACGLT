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

Classifier scores are model outputs used for prioritisation. Experimental assay measurements for the representative peptides are listed separately below.

## Representative peptide activities

`representative_peptide_activity.csv` contains the six synthesised black bean-derived peptides selected for the molecular interpretation figures in the manuscript. The rows follow the panel order in Figures 5 and 6.

`sequence` gives the peptide in one-letter amino acid notation. The two other columns give the mean measured scavenging activity (%) in the DPPH and ABTS assays. Values are rounded to six decimal places from the final experimental activity table used for regression. The negative apparent DPPH value for LFI is retained as recorded.

This subset documents the tabular assay labels for the representative peptides. Calculating the reported regression metrics uses the full experimental panel and the corresponding out-of-fold predictions.

## Variation in regression performance across five cross-validation repeats

[`regression_cv_repeat_variation.csv`](regression_cv_repeat_variation.csv) reports the mean ± sample SD of R², RMSE and MAE across five repeats of the original random five-fold validation of the locked 180-epoch regression model. The five held-out folds were pooled within each repeat to calculate each metric on 95 peptides per assay. RMSE and MAE are in percentage points (pp).

[`regression_cv_metrics_by_repeat.csv`](regression_cv_metrics_by_repeat.csv) contains the five values underlying each mean and SD. [`regression_mean_oof_performance.csv`](regression_mean_oof_performance.csv) reproduces the Table S2 full-model row using the same 950 out-of-fold predictions. For Table S2, the five predictions for each peptide and assay were averaged first, and then the metrics were calculated on the 95 peptides. This gives R² values of 0.80150 for DPPH and 0.83355 for ABTS.

## Table S5C sequence overlap

[`table_s5_sequence_overlap.csv`](table_s5_sequence_overlap.csv) reports exact matches and cumulative identity counts for the 1,086-peptide black bean library and the 95 synthesised peptides. Each query contributes at most once to a threshold count, based on its maximum global identity against the indicated reference set. The thresholds ≥90%, ≥80%, and ≥70% include exact matches. Identity is the number of exact matches divided by the number of full alignment columns, using the scoring rule in [`sequence_identity.py`](../sequence_identity.py).

The two reference sets are the 2,408 rows with `partition` equal to `development` and the complete 3,010-row matched dataset. Exact-match class columns refer to the reference labels. The library contained 11 exact matches to the development subset and 14 to the complete panel. None of the 95 synthesised peptides matched either reference exactly.

## Table S5D score–activity associations

[`table_s5_activity_correlations.csv`](table_s5_activity_correlations.csv) uses the original full-library screening scores and the final experimental DPPH and ABTS activities used for regression. We applied each identity filter separately to all 95 synthesised peptides. Requiring maximum identity below 70% to the matched development subset retained 77 peptides. Applying the same threshold to the complete matched dataset retained 72. The filters compare sequences against the matched reference panel. They do not establish that peptides were held out when the screening model was trained. P values are two-sided and unadjusted. These associations describe the selected, experimentally measured panel.

The final three columns give sums of squared centred ranks for scores and assay activity, and their centred cross-product. Ranks are calculated within each subset, with average ranks for ties. They allow direct numerical verification of Spearman's ρ as `centered_rank_cross_product / sqrt(score_rank_ss * activity_rank_ss)`. The reported P values use a Student t approximation with `n - 2` degrees of freedom and statistic `rho * sqrt((n - 2) / (1 - rho**2))`. This release provides aggregate counts and rank statistics for Table S5.
