"""ACGLT classifier architecture for precomputed peptide features.

The model classes and modality dropout are extracted from the original
ACGLT classification training source used in the Fig. 3 analysis:
01_FIG03_CLASSIFICATION_original_ACGLT_training_antioxidant_multitask_top1_reliable_training.py.
The release includes the model architecture and a synthetic smoke example.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_add_pool
from torch_geometric.utils import softmax as pyg_softmax


def modality_dropout_triplet(seq_feat: torch.Tensor, chem_feat: torch.Tensor, graph_feat: torch.Tensor, p: float = 0.0):
    if p <= 0:
        return seq_feat, chem_feat, graph_feat
    bsz = seq_feat.size(0)
    device = seq_feat.device
    mask = (torch.rand(bsz, 3, device=device) > p).float()
    dead_rows = mask.sum(dim=1) == 0
    if dead_rows.any():
        rescue = torch.randint(0, 3, (int(dead_rows.sum().item()),), device=device)
        mask[dead_rows] = 0.0
        mask[dead_rows, rescue] = 1.0
    return seq_feat * mask[:, 0:1], chem_feat * mask[:, 1:2], graph_feat * mask[:, 2:3]


class SeqEncoder(nn.Module):
    def __init__(self, input_dim: int, proj_dim: int = 192, dropout: float = 0.18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, proj_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class ChemEncoderBN(nn.Module):
    def __init__(self, input_dim: int, proj_dim: int = 192, dropout: float = 0.18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 320),
            nn.BatchNorm1d(320),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(320, proj_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class GraphAttentionEncoder(nn.Module):
    """GATv2 encoder for geometry-enhanced atom graphs."""

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 144, out_dim: int = 192, heads: int = 4, dropout: float = 0.18):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.conv3 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.atom_score = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(),
        )

    def _block(self, conv, norm, h, edge_index, edge_attr):
        m = conv(h, edge_index, edge_attr)
        m = F.elu(m)
        m = self.dropout(m)
        return norm(h + m)

    def forward(self, x, edge_index, edge_attr, batch, return_atom_attention: bool = False):
        h0 = self.node_proj(x)
        h1 = self._block(self.conv1, self.norm1, h0, edge_index, edge_attr)
        h2 = self._block(self.conv2, self.norm2, h1, edge_index, edge_attr)
        h3 = self._block(self.conv3, self.norm3, h2, edge_index, edge_attr)
        h = torch.cat([h1, h2, h3], dim=-1)

        raw_score = self.atom_score(h).squeeze(-1)
        atom_att = pyg_softmax(raw_score, batch)
        pooled = global_add_pool(h * atom_att.unsqueeze(-1), batch)
        graph_feat = self.out(pooled)

        if return_atom_attention:
            return graph_feat, atom_att, h
        return graph_feat


class ModalityGate(nn.Module):
    def __init__(self, feat_dim: int = 192, temperature: float = 1.25):
        super().__init__()
        self.temperature = max(float(temperature), 1e-3)
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 3),
        )

    def forward(self, seq_feat, chem_feat, graph_feat):
        joint = torch.cat([seq_feat, chem_feat, graph_feat], dim=1)
        logits = self.gate(joint) / self.temperature
        weights = torch.softmax(logits, dim=1)
        fused = (
            weights[:, 0:1] * seq_feat +
            weights[:, 1:2] * chem_feat +
            weights[:, 2:3] * graph_feat
        )
        return fused, weights


class AntioxClassifier(nn.Module):
    """Encode and fuse sequence, chemistry and atom-graph inputs.

    The PyG batch contains one row of seq_feat and chem_feat per graph, plus
    standard x, edge_index, edge_attr and batch fields. Forward returns one
    logit per graph and the three modality gate weights in that order.
    The reference feature widths are 38, 541, 35 and 18, respectively.
    """

    def __init__(self, seq_dim: int, chem_dim: int, node_dim: int, edge_dim: int, proj_dim: int = 192, dropout: float = 0.18, gate_temperature: float = 1.25, modality_dropout_p: float = 0.10):
        super().__init__()
        self.modality_dropout_p = float(modality_dropout_p)
        self.seq_encoder = SeqEncoder(seq_dim, proj_dim=proj_dim, dropout=dropout)
        self.chem_encoder = ChemEncoderBN(chem_dim, proj_dim=proj_dim, dropout=dropout)
        self.graph_encoder = GraphAttentionEncoder(node_dim, edge_dim, hidden_dim=128, out_dim=proj_dim, heads=4, dropout=dropout)
        self.gate = ModalityGate(feat_dim=proj_dim, temperature=gate_temperature)
        self.shared = nn.Sequential(
            nn.Linear(proj_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head_cls = nn.Linear(128, 1)

    def encode_modalities(self, batch):
        seq_x = batch.seq_feat
        chem_x = batch.chem_feat
        if seq_x.dim() == 1:
            seq_x = seq_x.view(1, -1)
        if chem_x.dim() == 1:
            chem_x = chem_x.view(1, -1)
        seq_feat = self.seq_encoder(seq_x)
        chem_feat = self.chem_encoder(chem_x)
        graph_feat = self.graph_encoder(batch.x, batch.edge_index, batch.edge_attr, batch.batch, return_atom_attention=False)
        return seq_feat, chem_feat, graph_feat

    def forward(self, batch):
        seq_feat, chem_feat, graph_feat = self.encode_modalities(batch)
        if self.training and self.modality_dropout_p > 0:
            seq_feat, chem_feat, graph_feat = modality_dropout_triplet(seq_feat, chem_feat, graph_feat, self.modality_dropout_p)
        fused, weights = self.gate(seq_feat, chem_feat, graph_feat)
        h = self.shared(fused)
        logits = self.head_cls(h)
        return logits, weights
