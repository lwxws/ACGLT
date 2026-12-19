# Assay-conditioned atom Transformer

[`model.py`](model.py) contains the core DPPH and ABTS regressor extracted from the locked study source `05_FIG05_07_08_REGRESSION_train_dense_assay_token_atom_transformer_free_attention.py`. The model uses 128-dimensional atom embeddings, three self-attention layers, four heads per layer, dropout 0.14, and separate DPPH and ABTS query tokens. The two predictions are ordered DPPH, ABTS.

## Inputs

`DenseAssayTokenAtomTransformer` accepts a batch of padded atom features and adjacency matrices, a Boolean atom mask and a batch of peptide descriptors. The locked run used 45 features per atom and 46 descriptors per peptide. The fold helper accepts one record per unique peptide in a fixed order and preserves the pairing of labels for both assays. Each record has an `index`, `sequence`, a float32 `x` array of shape `(n_atoms, 45)`, and a square `adj` array that includes self edges. Descriptors and activities are supplied as arrays of shape `(n_peptides, 46)` and `(n_peptides, 2)`, respectively.

## Training and validation

`iter_random_folds` implements the original five repeats of five shuffled folds for an identically ordered input panel. With one-based repeat and fold indices, the outer, validation and optimisation seeds are `7060 + (repeat - 1)`, `9100 + 43 * (repeat - 1) + fold` and `6200 + 101 * (repeat - 1) + fold`. The fold helper also accepts externally constructed splits and learns the descriptor and activity scaling from the fitting samples only.

The training code uses the study run's 180-epoch cap, AdamW (learning rate 0.0012, weight decay 0.00008), cosine learning-rate decay to 0.00001, training batches of 24 and validation and prediction batches of 32. The training objective combines Smooth L1 and a weighted ranking loss. The retained weights are selected by validation Smooth L1 with a minimum improvement of `1e-5` and a patience of 70 epochs. The public default matches the archived 180-epoch run.

## Smoke test

From the repository root, run the following command after installing the repository dependencies.

```bash
python -m regression.smoke_demo
```

The command runs one fold of training and prediction with random synthetic arrays on CPU. It checks the two-assay output shape and finiteness. This partial release contains the core regression implementation and a synthetic example. The [experimental panel and saved OOF predictions](../data/peptide_DPPH_ABTS.xlsx) allow recalculation of the full-model metrics in Table S2. Regenerating the predictions from sequences requires the study’s graph and descriptor preparation pipeline and trained checkpoints.
