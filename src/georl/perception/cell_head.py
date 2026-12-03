"""Geocell classification head on frozen, cached embeddings (component A, PLAN.md §4).

PIGEON-style haversine label smoothing: the target for an image at x is

    q(i | x) ∝ exp(-d(x, c_i) / tau)

over cell centres c_i (tau = 75 km in PIGEON). Nearby cells get credit, so the head
learns a geography-aware distribution instead of treating "one cell over" as a total
miss. That matters for the expected-score decoder D and for belief fusion B, which
both consume the full distribution.

Torch is imported here at module level; `georl.perception` does not import this
module, so the rest of the package stays torch-free.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
import torch
from torch import nn

from georl.geo import EARTH_RADIUS_KM
from georl.perception.geocells import latlon_to_xyz


class CellHead(nn.Module):
    def __init__(self, in_dim: int, n_cells: int, hidden: int = 1024, dropout: float = 0.1):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, n_cells),
            )
        else:
            self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, n_cells))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def smoothed_targets(true_xyz: torch.Tensor, cell_xyz: torch.Tensor, tau_km: float) -> torch.Tensor:
    """(B, 3) unit vectors × (C, 3) cell unit vectors -> (B, C) soft targets."""
    d = EARTH_RADIUS_KM * torch.arccos((true_xyz @ cell_xyz.T).clamp(-1.0, 1.0))
    return torch.softmax(-d / tau_km, dim=-1)


@dataclass
class TrainConfig:
    hidden: int = 1024
    dropout: float = 0.1
    epochs: int = 15
    batch_size: int = 4096
    lr: float = 2e-3
    weight_decay: float = 0.05
    tau_km: float = 75.0
    seed: int = 0
    device: str = "cpu"


@dataclass
class TrainResult:
    model: CellHead
    history: list[dict] = field(default_factory=list)


@torch.no_grad()
def iter_logits(model: nn.Module, x: np.ndarray, batch_size: int = 8192, device: str = "cpu") -> Iterator[np.ndarray]:
    """Logits in chunks (float32), so the full (N, C) matrix never has to fit in memory."""
    model.eval()
    for s in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.asarray(x[s : s + batch_size], dtype=np.float32)).to(device)
        yield model(xb).float().cpu().numpy()


def predict_logits(model: nn.Module, x: np.ndarray, **kw) -> np.ndarray:
    return np.concatenate(list(iter_logits(model, x, **kw)))


def train_cell_head(
    x_train: np.ndarray,
    latlon_train: np.ndarray,
    x_val: np.ndarray,
    labels_val: np.ndarray,
    cell_centers: np.ndarray,
    cfg: TrainConfig,
    log: Callable[[str], None] = print,
) -> TrainResult:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = cfg.device
    cell_xyz = torch.from_numpy(latlon_to_xyz(cell_centers[:, 0], cell_centers[:, 1])).float().to(dev)
    true_xyz = torch.from_numpy(latlon_to_xyz(latlon_train[:, 0], latlon_train[:, 1])).float()
    # Kept fp16 and cast per batch. On GPU the whole matrix lives in VRAM (1M x 768 fp16 = 1.5 GB),
    # which removes the host-to-device copy from every step.
    x_tr = torch.from_numpy(np.ascontiguousarray(x_train)).to(dev)
    true_xyz = true_xyz.to(dev)

    model = CellHead(x_train.shape[1], len(cell_centers), cfg.hidden, cfg.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(x_tr) / cfg.batch_size)
    total = cfg.epochs * steps_per_epoch
    warmup = max(1, total // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )
    res = TrainResult(model)
    for ep in range(cfg.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        perm = torch.from_numpy(rng.permutation(len(x_tr))).to(dev)
        for s in range(steps_per_epoch):
            idx = perm[s * cfg.batch_size : (s + 1) * cfg.batch_size]
            xb = x_tr[idx].float()
            q = smoothed_targets(true_xyz[idx], cell_xyz, cfg.tau_km)
            loss = -(q * torch.log_softmax(model(xb), -1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item()
        logits = predict_logits(model, x_val, device=dev)
        lp = torch.log_softmax(torch.from_numpy(logits), -1).numpy()
        rec = {
            "epoch": ep + 1,
            "train_loss": run_loss / steps_per_epoch,
            "val_nll": float(-lp[np.arange(len(lp)), labels_val].mean()),
            "val_top1": float((lp.argmax(1) == labels_val).mean()),
            "seconds": round(time.time() - t0, 1),
        }
        res.history.append(rec)
        log(str(rec))
    return res


__all__ = ["CellHead", "TrainConfig", "TrainResult", "iter_logits", "predict_logits", "smoothed_targets", "train_cell_head"]
