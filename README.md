# ACGLT reviewer materials

This repository accompanies the study *Experimentally grounded multimodal molecular learning enables antioxidant peptide screening and structure–activity interpretation*. It contains selected source code, a length-matched reference panel, the ranked black bean peptide library, six example activity measurements and the results for Table S5C and S5D.

The revised sequence analyses use **1,505 antioxidant and 1,505 background peptides**. The two classes have identical counts at every length from 2 to 20 residues. See the [data notes](data/README.md) for the matching procedure, partitions and assay filters.

| Path | Contents |
| --- | --- |
| [`classifier/`](classifier/) | ACGLT multimodal classifier architecture and a synthetic forward-pass example |
| [`regression/`](regression/) | Assay-conditioned atom Transformer, fold-fitting routines, and a synthetic smoke example |
| [`data/matched_3010.csv`](data/matched_3010.csv) | Length-matched reference panel with sequence, label, length and partition for each peptide |
| [`data/black_bean_peptide_library_1086.csv`](data/black_bean_peptide_library_1086.csv) | All 1,086 black bean peptide sequences, lengths, original screening ranks, and classifier scores |
| [`data/representative_peptide_activity.csv`](data/representative_peptide_activity.csv) | Six representative peptide sequences and their measured DPPH and ABTS activities |
| [`data/regression_mean_oof_performance.csv`](data/regression_mean_oof_performance.csv) | Full-model regression performance on mean out-of-fold predictions, corresponding to Table S2 |
| [`data/regression_cv_repeat_variation.csv`](data/regression_cv_repeat_variation.csv) | Variation in regression performance across five cross-validation repeats |
| [`data/regression_cv_metrics_by_repeat.csv`](data/regression_cv_metrics_by_repeat.csv) | Full-model regression metrics for the 95 test peptides in each repeat and assay |
| [`sequence_identity.py`](sequence_identity.py) | Global sequence identity calculation used for the sequence-independence analysis |
| [`data/table_s5_sequence_overlap.csv`](data/table_s5_sequence_overlap.csv) | Table S5C black bean library and synthesis-panel overlap counts |
| [`data/table_s5_activity_correlations.csv`](data/table_s5_activity_correlations.csv) | Table S5D Spearman correlations, P values, and aggregate rank statistics |

## Run the code examples

Create a Python 3.10 environment and install the dependencies from the repository root. The code examples run on CPU.

```bash
python -m pip install -r requirements.txt
python -m classifier.example
python -m regression.smoke_demo
python sequence_identity.py TVY TVYL
```

The identity example returns three exact matches across four alignment columns (75.00%). The classifier and regression smoke examples use synthetic feature inputs to exercise model interfaces.

## Release scope

The matched reference panel was created during revision for sequence comparisons. The original classification benchmark and library screening used separate model checkpoints. Matching did not involve retraining either model or rescoring the library. The library CSV records the original screening output behind Fig. 4A. The activity CSV contains measured percentages for the six representative peptides discussed in the manuscript. This release supports inspection of the model implementations, their input interfaces, and the sequence identity rule. Reproducing the manuscript's fitted predictions or benchmark scores requires additional study artifacts, including the complete training inputs and trained checkpoints.
