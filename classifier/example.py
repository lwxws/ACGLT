"""Run a CPU smoke check with synthetic features and randomly initialised weights.

From the repository root, run ``python -m classifier.example``.
"""

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from .model import AntioxClassifier


def make_example_graph(num_nodes):
    """Build a toy chain graph whose feature widths match the model inputs."""
    left = torch.arange(num_nodes - 1)
    right = left + 1
    return Data(
        x=torch.randn(num_nodes, 35),
        edge_index=torch.stack((torch.cat((left, right)), torch.cat((right, left)))),
        edge_attr=torch.randn(2 * (num_nodes - 1), 18),
        seq_feat=torch.randn(1, 38),
        chem_feat=torch.randn(1, 541),
    )


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    batch = Batch.from_data_list([make_example_graph(3), make_example_graph(5)])
    model = AntioxClassifier(seq_dim=38, chem_dim=541, node_dim=35, edge_dim=18, gate_temperature=1.28)

    model.train()
    logits, weights = model(batch)
    targets = torch.tensor([[0.0], [1.0]])
    F.binary_cross_entropy_with_logits(logits, targets).backward()
    assert model.head_cls.weight.grad is not None
    assert torch.isfinite(model.head_cls.weight.grad).all()

    model.eval()
    with torch.inference_mode():
        logits, weights = model(batch)
    assert logits.shape == (2, 1) and weights.shape == (2, 3)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    print("ACGLT classifier smoke check passed for two synthetic graphs.")


if __name__ == "__main__":
    main()
