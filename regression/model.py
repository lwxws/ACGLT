"""Dense assay-token atom Transformer and fold training for DPPH/ABTS regression."""

from __future__ import annotations

import math
import random
from typing import Iterable, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


ASSAYS = ("DPPH", "ABTS")


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PeptideAtomDataset(Dataset):
    def __init__(self, records: List[dict], concepts: np.ndarray, y_scaled: np.ndarray, indices: Iterable[int]):
        self.records = records
        self.concepts = concepts
        self.y_scaled = y_scaled
        self.indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict:
        i = self.indices[item]
        rec = self.records[i]
        return {
            "index": i,
            "sequence": rec["sequence"],
            "x": rec["x"],
            "adj": rec["adj"],
            "concept": self.concepts[i],
            "y": self.y_scaled[i],
        }


def collate_atom_batch(items: List[dict]) -> dict:
    max_n = max(item["x"].shape[0] for item in items)
    node_dim = items[0]["x"].shape[1]
    b = len(items)
    x = np.zeros((b, max_n, node_dim), dtype=np.float32)
    adj = np.zeros((b, max_n, max_n), dtype=np.float32)
    mask = np.zeros((b, max_n), dtype=bool)
    concept = np.stack([item["concept"] for item in items]).astype(np.float32)
    y = np.stack([item["y"] for item in items]).astype(np.float32)
    indices = np.array([item["index"] for item in items], dtype=np.int64)
    sequences = [item["sequence"] for item in items]
    for row, item in enumerate(items):
        n = item["x"].shape[0]
        x[row, :n] = item["x"]
        adj[row, :n, :n] = item["adj"]
        mask[row, :n] = True
    return {
        "x": torch.tensor(x, dtype=torch.float32),
        "adj": torch.tensor(adj, dtype=torch.float32),
        "mask": torch.tensor(mask, dtype=torch.bool),
        "concept": torch.tensor(concept, dtype=torch.float32),
        "y": torch.tensor(y, dtype=torch.float32),
        "index": torch.tensor(indices, dtype=torch.long),
        "sequence": sequences,
    }


def standardize_targets(y: np.ndarray, train_idx: np.ndarray):
    mean = y[train_idx].mean(axis=0)
    scale = y[train_idx].std(axis=0)
    scale[scale < 1e-6] = 1.0
    return (y - mean) / scale, mean, scale


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


class AtomSelfAttentionLayer(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, dropout: float = 0.12):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.edge_bias = nn.Parameter(torch.zeros(heads))
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor):
        b, n, _ = h.shape
        qkv = self.qkv(self.norm1(h)).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores + adj.unsqueeze(1) * self.edge_bias.view(1, self.heads, 1, 1)
        key_mask = ~mask[:, None, None, :]
        scores = scores.masked_fill(key_mask, -1e9)
        att = torch.softmax(scores, dim=-1)
        att = att.masked_fill((~mask)[:, None, :, None], 0.0)
        context = torch.matmul(att, v).transpose(1, 2).contiguous().view(b, n, self.dim)
        h = h + self.dropout(self.out(context))
        h = h + self.dropout(self.ff(self.norm2(h)))
        h = h * mask.unsqueeze(-1).float()
        return h, att


class DenseAssayTokenAtomTransformer(nn.Module):
    def __init__(self, node_dim: int, concept_dim: int, dim: int = 128, heads: int = 4, layers: int = 3, dropout: float = 0.14):
        super().__init__()
        self.node_proj = nn.Sequential(nn.Linear(node_dim, dim), nn.GELU(), nn.LayerNorm(dim), nn.Dropout(dropout))
        self.layers = nn.ModuleList([AtomSelfAttentionLayer(dim=dim, heads=heads, dropout=dropout) for _ in range(layers)])
        self.assay_token = nn.Parameter(torch.randn(2, dim) * 0.02)
        self.atom_key = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.concept_encoder = nn.Sequential(
            nn.LayerNorm(concept_dim),
            nn.Linear(concept_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 96),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim + 96 + dim),
            nn.Linear(dim + 96 + dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor, concept: torch.Tensor, return_attention: bool = False):
        h = self.node_proj(x) * mask.unsqueeze(-1).float()
        layer_atts = []
        for layer in self.layers:
            h, att = layer(h, adj, mask)
            layer_atts.append(att)
        key = self.atom_key(h)
        scores = torch.einsum("ad,bnd->ban", self.assay_token, key) / math.sqrt(key.shape[-1])
        scores = scores.masked_fill((~mask).unsqueeze(1), -1e9)
        atom_att = torch.softmax(scores, dim=-1)
        pooled = torch.einsum("ban,bnd->bad", atom_att, h)
        concept_feat = self.concept_encoder(concept)
        outs = []
        for assay_i in range(2):
            token = self.assay_token[assay_i].view(1, -1).expand(x.shape[0], -1)
            outs.append(self.head(torch.cat([pooled[:, assay_i], concept_feat, token], dim=1)))
        pred = torch.cat(outs, dim=1)
        if return_attention:
            return pred, atom_att, layer_atts
        return pred


def pairwise_rank_loss(pred: torch.Tensor, target: torch.Tensor, margin: float = 0.12) -> torch.Tensor:
    losses = []
    for j in range(pred.shape[1]):
        diff_y = target[:, j].unsqueeze(1) - target[:, j].unsqueeze(0)
        diff_p = pred[:, j].unsqueeze(1) - pred[:, j].unsqueeze(0)
        mask = diff_y.abs() > margin
        if mask.any():
            losses.append(F.softplus(-(diff_p * diff_y.sign()))[mask].mean())
    return torch.stack(losses).mean() if losses else pred.new_tensor(0.0)


def make_loader(records, concepts_scaled, y_scaled, indices, batch_size=24, shuffle=False):
    ds = PeptideAtomDataset(records, concepts_scaled, y_scaled, indices)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_atom_batch)


def train_one(records, concepts_scaled, y, train_idx, val_idx, device, seed, epochs=180):
    seed_all(seed)
    y_scaled, y_mean, y_scale = standardize_targets(y, train_idx)
    train_loader = make_loader(records, concepts_scaled, y_scaled, train_idx, batch_size=24, shuffle=True)
    val_loader = make_loader(records, concepts_scaled, y_scaled, val_idx, batch_size=32, shuffle=False)
    model = DenseAssayTokenAtomTransformer(records[0]["x"].shape[1], concepts_scaled.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=8e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best_state, best_val, bad, patience = None, float("inf"), 0, 70
    for _epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = to_device(batch, device)
            pred = model(batch["x"], batch["adj"], batch["mask"], batch["concept"])
            loss = F.smooth_l1_loss(pred, batch["y"]) + 0.08 * pairwise_rank_loss(pred, batch["y"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
        sched.step()
        model.eval()
        vals = []
        with torch.no_grad():
            for batch in val_loader:
                batch = to_device(batch, device)
                pred = model(batch["x"], batch["adj"], batch["mask"], batch["concept"])
                vals.append(float(F.smooth_l1_loss(pred, batch["y"]).detach().cpu()))
        val = float(np.mean(vals)) if vals else 0.0
        if val < best_val - 1e-5:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model, y_mean, y_scale, best_val


def predict(model, records, concepts_scaled, indices, y_mean, y_scale, device):
    y_dummy = np.zeros((len(records), 2), dtype=np.float32)
    loader = make_loader(records, concepts_scaled, y_dummy, indices, batch_size=32, shuffle=False)
    rows = []
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            pred = model(batch["x"], batch["adj"], batch["mask"], batch["concept"]).detach().cpu().numpy()
            pred = pred * y_scale + y_mean
            rows.append(pred)
    return np.vstack(rows)


def iter_random_folds(n_peptides, repeats=5):
    """Yield repeat, fold, fitting/validation/test indices, and fitting seed."""
    for repeat in range(repeats):
        splitter = KFold(n_splits=5, shuffle=True, random_state=7060 + repeat)
        for fold, (development, test) in enumerate(splitter.split(np.arange(n_peptides)), start=1):
            rng = np.random.default_rng(9100 + repeat * 43 + fold)
            shuffled = development.copy()
            rng.shuffle(shuffled)
            n_validation = max(8, int(round(0.18 * len(shuffled))))
            if n_validation >= len(shuffled):
                raise ValueError("Too few peptides for the archived internal validation rule")
            seed = 6200 + repeat * 101 + fold
            yield repeat + 1, fold, shuffled[n_validation:], shuffled[:n_validation], test, seed


def fit_predict_fold(records, concepts, activities, train, validation, test, device, seed, epochs=180):
    """Fit on prepared inputs and return held-out predictions and the best validation loss."""
    combined = np.concatenate([train, validation, test])
    if any(len(split) == 0 for split in (train, validation, test)) or len(np.unique(combined)) != len(combined):
        raise ValueError("Fitting, validation and test indices must be nonempty and disjoint")
    scaler = StandardScaler().fit(concepts[train])
    concepts_scaled = scaler.transform(concepts).astype(np.float32)
    model, mean, scale, validation_loss = train_one(
        records, concepts_scaled, activities, train, validation, device, seed, epochs=epochs,
    )
    predictions = predict(model, records, concepts_scaled, test, mean, scale, device)
    return predictions, validation_loss
