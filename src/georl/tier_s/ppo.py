"""PPO for Tier-S with the three H4 credit-assignment arms.

- terminal:     reward = score at commit minus step costs.
- phi_expected: plus potential shaping with Φ = E_{g~P}[S(g, g*)] under the calibrated belief.
- phi_argmax:   plus potential shaping with Φ = S(argmax P, g*).
- branch:       terminal reward, but at a sample of visited states the env is forked into a commit,
                a look and a move branch. Each branch is played to the end with the current policy
                and the three returns replace that state's single advantage estimate.

Shaping is r + γΦ(s') − Φ(s) with Φ(terminal) = 0 (Ng et al.), so the optimal policy is the same in
every arm. Rewards are in thousands of points; costs are given in points per step.

The branch estimator: with groups b ∈ {commit, look, move}, a_b ~ π(·|b, s) and G_b the branch
return, Σ_b π(b|s) (G_b − V(s)) ∇ log π(a_b|s) is an unbiased on-policy gradient at s, because it sums
over b exactly instead of sampling it. Environment steps spent inside branches count towards the
arm's step total, so sample-efficiency comparisons are fair.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import torch

from georl.tier_s.policy import ActorCritic, sample
from georl.tier_s.sim import COMMIT, MOVE0, Obs, Sim, State

ARMS = ("terminal", "phi_expected", "phi_argmax", "branch")
SCALE = 1000.0


@dataclass
class PPOConfig:
    arm: str = "phi_expected"
    cost_look: float = 5.0   # points per rotate
    cost_move: float = 5.0   # points per move
    total_steps: int = 3_000_000
    n_envs: int = 512
    horizon: int = 32
    epochs: int = 4
    minibatch: int = 4096
    lr: float = 5e-4
    gamma: float = 1.0       # undiscounted: a step costs exactly `cost` points, no hidden time preference
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_start: float = 0.01
    ent_end: float = 0.001
    max_grad_norm: float = 0.5
    forks: int = 256         # branch arm: forked states per iteration
    eval_every: int = 10     # iterations


def _phi(o: Obs, arm: str) -> torch.Tensor:
    if arm == "phi_expected":
        return o.phi_expected / SCALE
    if arm == "phi_argmax":
        return o.phi_argmax / SCALE
    return torch.zeros_like(o.phi_argmax)


def _costs(a: torch.Tensor, cfg: PPOConfig) -> torch.Tensor:
    return torch.where(a >= MOVE0, cfg.cost_move, cfg.cost_look) / SCALE


@torch.no_grad()
def play_out(sim: Sim, net: ActorCritic, s: State, a: torch.Tensor, cfg: PPOConfig,
             gen: torch.Generator) -> tuple[torch.Tensor, int]:
    """Undiscounted terminal-reward return of taking `a` in `s`, then following the policy. (returns, env steps)"""
    ret = torch.zeros(len(s), device=a.device)
    ids, used = torch.arange(len(s), device=a.device), 0
    o = sim.observe(s)
    while len(s):
        used += len(s)
        done = a == COMMIT
        ret[ids[done]] += o.phi_argmax[done] / SCALE
        s, a, ids = s.take(~done), a[~done], ids[~done]
        if len(s):
            ret[ids] -= _costs(a, cfg)
            sim.step(s, a)
            o = sim.observe(s)
            a = sample(net.logits(o.policy_inputs()), gen)
    return ret, used


@torch.no_grad()
def branch_samples(sim: Sim, net: ActorCritic, s: State, cfg: PPOConfig,
                   gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """(actions, returns, group probabilities), each (n, 3) for commit / look / move, and env steps used."""
    lp = net.logits(sim.observe(s).policy_inputs())
    p = lp.exp()
    groups = [slice(COMMIT, COMMIT + 1), slice(COMMIT + 1, MOVE0), slice(MOVE0, None)]
    acts, probs = [], []
    for g in groups:
        q = torch.zeros_like(p)
        q[:, g] = p[:, g]
        probs.append(q.sum(-1))
        # a group with (numerically) no probability gets weight 0; sample something legal in its place
        q[:, COMMIT] += (probs[-1] <= 1e-12)
        acts.append(torch.multinomial(q, 1, generator=gen).squeeze(-1))
    n = len(s)
    ret, used = play_out(sim, net, State.cat([s, s, s]), torch.cat(acts), cfg, gen)
    return torch.stack(acts, 1), ret.view(3, n).T, torch.stack(probs, 1), used - n  # commits cost no env step


def train(sim: Sim, net: ActorCritic, cfg: PPOConfig, train_locs: torch.Tensor, seed: int,
          evaluate: Callable[[ActorCritic], dict[str, float]] | None = None,
          log: Callable[[dict[str, Any]], None] = lambda r: None) -> int:
    """Train in place; returns env steps used (rollouts + forks)."""
    if cfg.arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    dev = sim.d.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    s = sim.random_start(cfg.n_envs, train_locs, gen)
    o = sim.observe(s)
    used, it, t0 = 0, 0, time.time()
    per_t = max(cfg.forks // cfg.horizon, 1)
    while used < cfg.total_steps:
        frac = used / cfg.total_steps
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1 - frac)
        ent_coef = cfg.ent_start + frac * (cfg.ent_end - cfg.ent_start)
        if evaluate is not None and it % cfg.eval_every == 0:
            log({"env_steps": used, "seconds": time.time() - t0, **evaluate(net)})

        # ---------------------------------------------------------- rollout
        X: dict[str, list] = {k: [] for k in Obs.POLICY}
        A, LP, V, R, DONE, fork_s, fork_i = [], [], [], [], [], [], []
        for t in range(cfg.horizon):
            x = o.policy_inputs()
            with torch.no_grad():
                lp, v = net.logits(x), net.values(x)
            a = sample(lp, gen)
            if cfg.arm == "branch":
                ok = (s.t < sim.budget).nonzero().squeeze(-1)
                pick = ok[torch.randperm(len(ok), device=dev, generator=gen)[:per_t]]
                fork_s.append(s.take(pick))
                fork_i.append(t * cfg.n_envs + pick)
            done = a == COMMIT
            phi, r = _phi(o, cfg.arm), torch.empty(cfg.n_envs, device=dev)
            r[done] = o.phi_argmax[done] / SCALE - phi[done]
            go = (~done).nonzero().squeeze(-1)
            if len(go):
                sub = s.take(go)
                sim.step(sub, a[go])
                s.put(go, sub)
            if bool(done.any()):
                i = done.nonzero().squeeze(-1)
                s.put(i, sim.random_start(len(i), train_locs, gen))
            o2 = sim.observe(s)
            r[go] = -_costs(a[go], cfg) + cfg.gamma * _phi(o2, cfg.arm)[go] - phi[go]
            for k in Obs.POLICY:
                X[k].append(x[k])
            for lst, val in ((A, a), (LP, lp.gather(1, a[:, None]).squeeze(1)), (V, v), (R, r), (DONE, done)):
                lst.append(val)
            o = o2
        used += cfg.n_envs * cfg.horizon
        with torch.no_grad():
            nxt = net.values(o.policy_inputs())
        adv, last = torch.zeros(cfg.horizon, cfg.n_envs, device=dev), torch.zeros(cfg.n_envs, device=dev)
        for t in reversed(range(cfg.horizon)):
            live = (~DONE[t]).float()
            last = R[t] + cfg.gamma * nxt * live - V[t] + cfg.gamma * cfg.lam * live * last
            adv[t], nxt = last, V[t]
        batch = {k: torch.cat(v) for k, v in X.items()}
        val = torch.cat(V)
        ret, adv = adv.flatten() + val, adv.flatten()
        state_i = torch.arange(len(adv), device=dev)
        act, logp, w = torch.cat(A), torch.cat(LP), torch.ones(len(adv), device=dev)

        # ----------------------------------------------------------- forks
        if cfg.arm == "branch":
            fi = torch.cat(fork_i)
            fa, fr, fp, extra = branch_samples(sim, net, State.cat(fork_s), cfg, gen)
            used += extra
            with torch.no_grad():
                flp = net.logits({k: v[fi] for k, v in batch.items()}).gather(1, fa)
            w[fi] = 0.0  # the three branches replace this state's sampled action
            state_i = torch.cat([state_i, fi.repeat_interleave(3)])
            act, logp = torch.cat([act, fa.flatten()]), torch.cat([logp, flp.flatten()])
            adv = torch.cat([adv, (fr - val[fi, None]).flatten()])
            w = torch.cat([w, fp.flatten()])
        is_roll = torch.arange(len(act), device=dev) < len(ret)

        # ---------------------------------------------------------- update
        stats = []
        for _ in range(cfg.epochs):
            for mb in torch.randperm(len(act), device=dev, generator=gen).split(cfg.minibatch):
                x = {k: v[state_i[mb]] for k, v in batch.items()}
                lp = net.logits(x)
                new = lp.gather(1, act[mb, None]).squeeze(1)
                ratio = (new - logp[mb]).exp()
                ww = w[mb] / w[mb].sum().clamp(min=1e-6)
                ad = adv[mb]
                mean = (ww * ad).sum()
                ad = (ad - mean) / ((ww * (ad - mean) ** 2).sum().sqrt() + 1e-6)
                pg = -(ww * torch.minimum(ratio * ad, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * ad)).sum()
                roll = is_roll[mb]
                v = net.values(x)
                vf = ((v - ret[state_i[mb]]) ** 2)[roll].mean()
                # the entropy of illegal actions is exactly 0 (exp(-1e9) = 0)
                ent = -(lp.exp() * lp).sum(-1)[roll].mean()
                loss = pg + cfg.vf_coef * vf - ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
                stats.append(torch.stack([vf.detach(), ent.detach()]))
        it += 1
        if not bool(torch.isfinite(torch.stack(stats)).all()):
            raise FloatingPointError(f"non-finite loss at iteration {it}")
    if evaluate is not None:
        log({"env_steps": used, "seconds": time.time() - t0, **evaluate(net)})
    return used
