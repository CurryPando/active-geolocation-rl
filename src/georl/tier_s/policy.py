"""Tier-S actor-critic: a small MLP over belief or stacked-view memory plus map features."""

from __future__ import annotations

import torch
from torch import nn

from georl.tier_s.sim import MOVE0, N_BELIEF, N_CAND, N_GLOB


def mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.Tanh()]
    return nn.Sequential(*layers)


class Memory(nn.Module):
    """belief: the belief diagnostics. stack: the last K views' (frozen) embeddings instead."""

    def __init__(self, kind: str, hist_len: int, view_feats: torch.Tensor | None, width: int):
        super().__init__()
        self.kind = kind
        if kind == "belief":
            self.enc = mlp(N_BELIEF, width)
        elif kind == "stack":
            if view_feats is None:
                raise ValueError("stack memory needs SimData(view_feats=...)")
            self.feats = [view_feats]  # in a list: shared, not a parameter or buffer
            self.proj = nn.Linear(view_feats.shape[1], 32)
            self.enc = mlp(hist_len * 33, width)
        else:
            raise ValueError(f"unknown memory {kind!r}")

    def forward(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.kind == "belief":
            return self.enc(x["belief"])
        valid = (x["hist"] >= 0).float()[..., None]
        z = torch.tanh(self.proj(self.feats[0][x["hist"].clamp(min=0)])) * valid
        return self.enc(torch.cat([z, valid], -1).flatten(1))


class ActorCritic(nn.Module):
    def __init__(self, memory: str = "belief", hist_len: int = 8, view_feats: torch.Tensor | None = None,
                 width: int = 128, commit_bias: float = -2.0):
        super().__init__()
        self.mem_pi, self.mem_v = (Memory(memory, hist_len, view_feats, width) for _ in range(2))
        self.pi, self.v = (mlp(width + N_GLOB, width, width) for _ in range(2))
        self.base = nn.Linear(width, MOVE0)
        self.move = nn.Sequential(nn.Linear(width + N_CAND, 64), nn.Tanh(), nn.Linear(64, 1))
        self.value = nn.Linear(width, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 2**0.5)
                nn.init.zeros_(m.bias)
        for m in (self.base, self.move[-1]):
            nn.init.orthogonal_(m.weight, 0.01)
        nn.init.orthogonal_(self.value.weight, 1.0)
        with torch.no_grad():
            self.base.bias[0] = commit_bias  # start by exploring, so late states get visited

    def logits(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        z = self.pi(torch.cat([self.mem_pi(x), x["glob"]], -1))
        mv = self.move(torch.cat([z[:, None].expand(-1, x["cand"].shape[1], -1), x["cand"]], -1)).squeeze(-1)
        return torch.log_softmax(torch.cat([self.base(z), mv], -1).masked_fill(~x["mask"], -1e9), -1)

    def values(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.value(self.v(torch.cat([self.mem_v(x), x["glob"]], -1))).squeeze(-1)


def greedy(net: ActorCritic):
    return lambda s, o: net.logits(o.policy_inputs()).argmax(-1)


def sampler(net: ActorCritic, gen: torch.Generator):
    return lambda s, o: sample(net.logits(o.policy_inputs()), gen)


def sample(logp: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return torch.multinomial(logp.exp(), 1, generator=gen).squeeze(-1)
