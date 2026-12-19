"""Exercise one CPU training fold with synthetic inputs and a two-epoch limit."""

import numpy as np
import torch

from .model import ASSAYS, fit_predict_fold, iter_random_folds


def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    records = []
    for index in range(15):
        n_atoms = 4 + index % 3
        adjacency = np.eye(n_atoms, dtype=np.float32)
        edges = np.arange(n_atoms - 1)
        adjacency[edges, edges + 1] = adjacency[edges + 1, edges] = 1
        records.append({
            "index": index,
            "sequence": f"synthetic-{index:02d}",
            "x": rng.normal(size=(n_atoms, 45)).astype(np.float32),
            "adj": adjacency,
        })
    descriptors = rng.normal(size=(len(records), 46)).astype(np.float32)
    targets = rng.normal(size=(len(records), len(ASSAYS))).astype(np.float32)
    _, _, train, validation, test, seed = next(iter_random_folds(len(records)))
    predicted, best_validation_loss = fit_predict_fold(
        records, descriptors, targets, train, validation, test, torch.device("cpu"), seed, epochs=2,
    )
    assert predicted.shape == (len(test), len(ASSAYS))
    assert np.isfinite(predicted).all() and np.isfinite(best_validation_loss)
    print(f"Synthetic regression smoke test passed. Prediction shape {predicted.shape} ({', '.join(ASSAYS)}).")


if __name__ == "__main__":
    main()
