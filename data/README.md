# Study data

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

## Table S5C sequence overlap

[`table_s5_sequence_overlap.csv`](table_s5_sequence_overlap.csv) reports exact matches and cumulative identity counts for the 1,086-peptide black bean library and the 95 synthesised peptides. Each query contributes at most once to a threshold count, based on its maximum global identity against the indicated reference set. The thresholds ≥90%, ≥80%, and ≥70% include exact matches. Identity is the number of exact matches divided by the number of full alignment columns, using the scoring rule in [`sequence_identity.py`](../sequence_identity.py).

The original classification benchmark and the model used for library screening had separate checkpoints and reference partitions. The screening-model fitting set contains the samples used for gradient fitting. Its development set also includes the samples used for validation. The nine exact library matches to the screening-model fitting set were known antioxidant peptides, and none was among the 95 synthesised peptides. Exact-match class columns refer to the reference labels.

## Table S5D score–activity associations

[`table_s5_activity_correlations.csv`](table_s5_activity_correlations.csv) uses the original full-library screening scores and the final experimental DPPH and ABTS activities used for regression. It reports values for all 95 synthesised peptides and for the two subsets with strictly less than 70% maximum identity to the screening model's fitting or development set. P values are two-sided and unadjusted. These associations describe the selected, experimentally measured panel.

The final three columns give sums of squared centered ranks for scores and assay activity, and their centered cross-product. Ranks are calculated within each subset, with average ranks for ties. They allow direct numerical verification of Spearman's ρ as `centered_rank_cross_product / sqrt(score_rank_ss * activity_rank_ss)`. The reported P values use a Student t approximation with `n - 2` degrees of freedom and statistic `rho * sqrt((n - 2) / (1 - rho**2))`. This release provides aggregate counts and rank statistics for Table S5.
