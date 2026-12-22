"""Batched torch simulator of E2 over cached cell log-probs, for Tier-S RL.

Same rules as `PanoGraphEnv` + `ForcedCommitWrapper` + argmax `BeliefGuessProvider`, but
thousands of episodes step together on the GPU. `scripts/phase3/check_sim.py` replays logged
Phase 2 baselines through it and requires identical steps and scores.

Actions (integer): 0 = commit(decoder D), 1 = rotate -45°, 2 = rotate +45°, 3+j = move to the
j-th neighbour (neighbours sorted by id, as in `Observation.neighbors`). Zoom is left out: the
belief ignores zoomed views (full-FOV gating), so here it could only waste a step. Once the
budget is spent only commit is legal, which is what the forced-commit wrapper does.

What the policy may see (`Obs.belief`, `glob`, `cand`, `hist`) uses only what the agent has
observed. Neighbour distances to the nearest unvisited node are computed from all-pairs hops but
equal a BFS over the *known* map: every node before the nearest unvisited one is visited, so its
edges are known. `phi_*` and everything derived from `truth` is PRIVILEGED (training only).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
from typing import Callable, Sequence

import numpy as np
import torch

from georl.envs.mapillary_env import MapillaryWorld, road_angle_deg
from georl.envs.pano_render import view_id
from georl.geo import haversine_km
from georl.rewards.score import geoguessr_score, score_guess

COMMIT, LEFT, RIGHT, MOVE0 = 0, 1, 2, 3
FAR = 999
N_BELIEF, N_GLOB, N_CAND = 6, 14, 6
CALIBRATED = (0.36, 0.90)  # overridden by runs/phase2/fusion_fit.json in the scripts
PHASE1 = (0.45, 0.75)


class SimData:
    """All static tensors for one head seed (about 0.9 GB on the GPU)."""

    def __init__(self, world: MapillaryWorld, device: str | torch.device = "cuda",
                 calibrated: tuple[float, float] = CALIBRATED, view_feats: np.ndarray | None = None,
                 deg_norm: int | None = None):
        self.world, self.device, self.calibrated = world, torch.device(device), calibrated
        self.loc_ids = list(world.loc_ids)
        self.loc_index = {l: i for i, l in enumerate(self.loc_ids)}
        locs = [world.locations[l] for l in self.loc_ids]
        heads = {l.headings for l in locs}
        if len(heads) != 1:
            raise ValueError("all locations must share one set of headings")
        hs = np.asarray(heads.pop())
        self.n_head = H = len(hs)
        if not np.allclose(hs, np.arange(H) * 360.0 / H):
            raise ValueError("headings must be evenly spaced from 0")

        self.node_ids = [n for l in locs for n in l.graph.nodes]
        self.gidx = {}
        off, sizes = [], []
        for i, l in enumerate(locs):
            off.append(len(self.gidx))
            sizes.append(len(l.graph))
            for n in l.graph.nodes:
                self.gidx[(i, n)] = len(self.gidx)
        G, M = len(self.node_ids), max(sizes)
        D = max(len(l.graph.neighbors(n)) for l in locs for n in l.graph.nodes)
        self.n_nodes, self.max_nodes, self.max_deg = G, M, D
        # Policies see degree / deg_norm. A trained policy needs its *training* world's value on any other world.
        self.deg_norm = D if deg_norm is None else deg_norm
        nbr, brg = np.full((G, D), -1), np.zeros((G, D), np.float32)
        arr, vrow = np.zeros((G, D), np.int64), np.zeros((G, H), np.int64)
        road = np.full((G, H), 45.0, np.float32)  # 45 = "no road axis known" (never happens: no isolated nodes)
        loc_of, local = np.zeros(G, np.int64), np.zeros(G, np.int64)
        hop = np.full((len(locs), M, M), FAR, np.int16)
        self.latlon = np.zeros((G, 2))
        for i, l in enumerate(locs):
            for j, n in enumerate(l.graph.nodes):
                g = off[i] + j
                loc_of[g], local[g] = i, j
                self.latlon[g] = l.graph.nodes[n].lat, l.graph.nodes[n].lon
                for h in range(H):
                    vrow[g, h] = world.row[view_id(n, l.headings[h], 1.0)]
                    a = road_angle_deg(l, n, l.headings[h])
                    if a is not None:
                        road[g, h] = a
                for k, (m, b) in enumerate(l.graph.neighbors(n)):
                    nbr[g, k], brg[g, k] = self.gidx[(i, m)], b
                    arr[g, k] = int(np.argmin(np.abs((hs - b + 180.0) % 360.0 - 180.0)))
                dist, q = {n: 0}, deque([n])
                while q:
                    u = q.popleft()
                    hop[i, j, self.gidx[(i, u)] - off[i]] = dist[u]
                    for v in l.graph.edges.get(u, {}):
                        if v not in dist:
                            dist[v] = dist[u] + 1
                            q.append(v)

        # keep only these locations' views, so a subset world stays small on the GPU
        rows, inv = np.unique(vrow, return_inverse=True)
        vrow = inv.reshape(vrow.shape)
        view_feats = None if view_feats is None else view_feats[rows]

        t = lambda x, dt=None: torch.as_tensor(x, dtype=dt, device=self.device)  # noqa: E731
        self.nbr, self.brg, self.arr, self.vrow, self.road = t(nbr), t(brg), t(arr), t(vrow), t(road)
        self.loc_of, self.local, self.hop = t(loc_of), t(local), t(hop)
        self.off, self.sizes = t(off), t(sizes)
        self.logp = torch.from_numpy(np.array(world.logp[rows])).to(self.device)  # fp16 (V, C)
        # exact re-normaliser per view, so pooled sums equal the numpy provider's
        self.logz = torch.cat([torch.logsumexp(c.double(), -1) for c in self.logp.split(2048)])
        c = world.cells
        self.n_cells = len(c)
        self.cell_score = t(np.stack([geoguessr_score(haversine_km(a, b, c[:, 0], c[:, 1])) for a, b in c]),
                            torch.float32)
        self.truth_score = t(np.stack([geoguessr_score(haversine_km(a, b, c[:, 0], c[:, 1])) for a, b in self.latlon]),
                             torch.float32)
        self.exact: dict[tuple[int, int], tuple[float, float]] = {}
        self.view_feats = None if view_feats is None else t(view_feats, torch.float32)

    def loc_tensor(self, loc_ids: Sequence[str]) -> torch.Tensor:
        return torch.tensor([self.loc_index[l] for l in loc_ids], device=self.device)


@dataclass
class State:
    truth: torch.Tensor     # (N,) start node = target; PRIVILEGED
    node: torch.Tensor      # (N,)
    h: torch.Tensor         # (N,) heading index
    t: torch.Tensor         # (N,) steps used
    view_sum: torch.Tensor  # (N, C) float64
    n_views: torch.Tensor   # (N,)
    seen: torch.Tensor      # (N, max_nodes, H) bool
    hist: torch.Tensor      # (N, K) rows of the last K distinct views, oldest first, -1 = empty

    def take(self, idx: torch.Tensor) -> "State":
        return State(*(getattr(self, f.name)[idx] for f in fields(self)))

    def put(self, idx: torch.Tensor, other: "State") -> None:
        for f in fields(self):
            getattr(self, f.name)[idx] = getattr(other, f.name)

    @staticmethod
    def cat(states: Sequence["State"]) -> "State":
        return State(*(torch.cat([getattr(s, f.name) for s in states]) for f in fields(State)))

    def __len__(self) -> int:
        return len(self.node)


@dataclass
class Obs:
    belief: torch.Tensor   # (N, N_BELIEF)
    glob: torch.Tensor     # (N, N_GLOB) pose, budget and map features
    cand: torch.Tensor     # (N, D, N_CAND) per-neighbour features
    hist: torch.Tensor     # (N, K)
    mask: torch.Tensor     # (N, 3 + D) legal actions
    guess: torch.Tensor    # (N,) argmax cell
    es_cal: torch.Tensor   # self-assessed E[S], points
    es_p1: torch.Tensor
    frontier: torch.Tensor  # (N,) neighbour slot of FrontierExplorer's next move, -1 = nothing unvisited
    phi_expected: torch.Tensor  # PRIVILEGED, points
    phi_argmax: torch.Tensor    # PRIVILEGED, points

    POLICY = ("belief", "glob", "cand", "hist", "mask")

    def policy_inputs(self) -> dict[str, torch.Tensor]:
        return {k: getattr(self, k) for k in self.POLICY}


class Sim:
    """Episode dynamics over a SimData. Cheap to create, so budgets can share one SimData."""

    def __init__(self, data: SimData, budget: int = 40, hist_len: int = 8, arrive_offset: int = 0):
        self.d, self.budget, self.hist_len = data, budget, hist_len
        self.arrive_offset = arrive_offset  # heading steps added after a move (side-facing ablation: 2)
        self.n_actions = MOVE0 + data.max_deg

    # ------------------------------------------------------------ episodes
    def start(self, node: torch.Tensor, h: torch.Tensor) -> State:
        d, n = self.d, len(node)
        s = State(node.clone(), node.clone(), h.clone(), torch.zeros_like(node),
                  torch.zeros(n, d.n_cells, dtype=torch.float64, device=d.device), torch.zeros_like(node),
                  torch.zeros(n, d.max_nodes, d.n_head, dtype=torch.bool, device=d.device),
                  torch.full((n, self.hist_len), -1, device=d.device))
        self._see(s)
        return s

    def random_start(self, n: int, locs: torch.Tensor, gen: torch.Generator) -> State:
        """Uniform location, then uniform node and heading."""
        d = self.d
        l = locs[torch.randint(len(locs), (n,), device=d.device, generator=gen)]
        u = torch.rand(n, device=d.device, generator=gen, dtype=torch.float64)
        return self.start(d.off[l] + (u * d.sizes[l]).long(),
                          torch.randint(d.n_head, (n,), device=d.device, generator=gen))

    def _see(self, s: State) -> torch.Tensor:
        """Add the current view to the belief unless it was already seen. Returns the new-view mask."""
        d = self.d
        r = torch.arange(len(s), device=d.device)
        loc = d.local[s.node]
        new = ~s.seen[r, loc, s.h]
        s.seen[r, loc, s.h] = True
        row = d.vrow[s.node, s.h]
        lp = d.logp[row].double() - d.logz[row, None]
        s.view_sum += lp * new[:, None]
        s.n_views = s.n_views + new
        shifted = torch.cat([s.hist[:, 1:], row[:, None]], 1)
        s.hist = torch.where(new[:, None], shifted, s.hist)
        return new

    def step(self, s: State, a: torch.Tensor) -> torch.Tensor:
        """Apply non-commit actions in place (the caller handles commits). Returns the new-view mask."""
        d = self.d
        if bool(((a == COMMIT) | (s.t >= self.budget)).any()):
            raise ValueError("commit and post-budget actions must be handled by the caller")
        mv = a >= MOVE0
        slot = (a - MOVE0).clamp(min=0)
        dest = d.nbr[s.node, slot]
        if bool((mv & (dest < 0)).any()):
            raise ValueError("move to a missing neighbour")
        turn = (a == RIGHT).long() - (a == LEFT).long()
        s.h = torch.where(mv, d.arr[s.node, slot] + self.arrive_offset, s.h + turn) % d.n_head
        s.node = torch.where(mv, dest, s.node)
        s.t = s.t + 1
        return self._see(s)

    # --------------------------------------------------------- observation
    @staticmethod
    def _pool(centred: torch.Tensor, n_views: torch.Tensor, ab: tuple[float, float]) -> torch.Tensor:
        """Log-probs of the tempered belief. Sums are kept in float64; after centring, float32 is enough."""
        return torch.log_softmax((ab[0] / n_views.float() ** ab[1])[:, None] * centred, -1)

    def observe(self, s: State) -> Obs:
        d = self.d
        n, H = len(s), d.n_head
        r = torch.arange(n, device=d.device)
        top, guess = s.view_sum.max(-1)
        centred = (s.view_sum - top[:, None]).float()
        lp = self._pool(centred, s.n_views, d.calibrated)
        p = lp.exp()
        sg = d.cell_score[guess]
        es_cal = (p * sg).sum(-1)
        es_p1 = (self._pool(centred, s.n_views, PHASE1).exp() * sg).sum(-1)
        top2 = p.topk(2, -1).values
        ent = -(p * lp).sum(-1)
        ts = d.truth_score[s.truth]
        belief = torch.stack([es_cal / 5000, es_p1 / 5000, top2[:, 0], top2[:, 0] - top2[:, 1],
                              ent / float(np.log(d.n_cells)), s.n_views / 40], -1)

        # map: hops from each neighbour to the nearest unvisited node
        loc = d.loc_of[s.node]
        nb = d.nbr[s.node]
        has = nb >= 0
        nbl = d.local[nb.clamp(min=0)]
        visited = s.seen.any(-1)
        dist = d.hop[loc[:, None], nbl].long()                                 # (N, D, max_nodes)
        dist = dist.masked_fill(visited[:, None, :], FAR).amin(-1).masked_fill(~has, FAR)
        best = dist.amin(-1)
        first = (dist == best[:, None]).long().argmax(-1)                      # first minimum = BFS order
        frontier = torch.where(best < FAR, first, torch.full_like(first, -1))

        ang = 2 * np.pi / H * s.h
        rel = torch.deg2rad(d.brg[s.node]) - ang[:, None]
        arr = (d.arr[s.node] + self.arrive_offset) % H
        cand = torch.stack([torch.cos(rel), torch.sin(rel), (~visited[r[:, None], nbl]).float(),
                            dist.clamp(max=10) / 10,
                            (torch.arange(d.max_deg, device=d.device)[None] == frontier[:, None]).float(),
                            s.seen[r[:, None], nbl, arr].float()], -1) * has[..., None]

        cur = d.local[s.node]
        lh, rh = (s.h - 1) % H, (s.h + 1) % H
        left = (self.budget - s.t)
        glob = torch.stack([s.t / 40, left / 40, (left <= 0).float(),
                            s.seen[r, cur].float().mean(-1), s.seen[r, cur, lh].float(), s.seen[r, cur, rh].float(),
                            d.road[s.node, s.h] / 90, d.road[s.node, lh] / 90, d.road[s.node, rh] / 90,
                            has.sum(-1) / d.deg_norm, (frontier < 0).float(), best.clamp(max=10) / 10,
                            visited.sum(-1) / 40, torch.full_like(ang, self.budget / 40)], -1).float()
        alive = left > 0
        mask = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=d.device), alive[:, None].expand(-1, 2),
                          has & alive[:, None]], 1)
        return Obs(belief.float(), glob, cand.float(), s.hist.clone(), mask, guess, es_cal, es_p1, frontier,
                   (p * ts).sum(-1), ts[r, guess])

    def seen_counts(self, s: State) -> torch.Tensor:
        """Distinct headings seen at the current node."""
        return s.seen[torch.arange(len(s), device=self.d.device), self.d.local[s.node]].sum(-1)

    # ---------------------------------------------------------- evaluation
    @torch.no_grad()
    def run_episodes(self, act: Callable[[State, Obs], torch.Tensor], node: torch.Tensor, h: torch.Tensor,
                     batch: int = 1024) -> dict[str, np.ndarray]:
        """Play every start to its commit. Scores use the haversine table; see `exact_scores`."""
        out: dict[str, list] = {k: [] for k in ("cell", "score", "steps", "moves", "views", "axis_views", "side_views")}
        for a in range(0, len(node), batch):
            self._run_batch(act, node[a:a + batch], h[a:a + batch], out)
        return {k: np.concatenate(v) for k, v in out.items()}

    def _run_batch(self, act, node, h, out) -> None:
        d, n = self.d, len(node)
        s = self.start(node, h)
        res = {k: torch.zeros(n, dtype=torch.float32 if k == "score" else torch.long, device=d.device) for k in out}
        ids = torch.arange(n, device=d.device)

        def log_view(i, st, new):
            b = torch.round(d.road[st.node, st.h] / 45)
            res["views"][i] += new
            res["axis_views"][i] += new & (b == 0)
            res["side_views"][i] += new & (b == 2)

        log_view(ids, s, torch.ones(n, dtype=torch.bool, device=d.device))
        while len(s):
            o = self.observe(s)
            a = torch.where(s.t >= self.budget, torch.zeros_like(s.t), act(s, o))
            done = a == COMMIT
            i = ids[done]
            res["cell"][i], res["score"][i], res["steps"][i] = o.guess[done], o.phi_argmax[done], s.t[done]
            keep = ~done
            s, a, ids = s.take(keep), a[keep], ids[keep]
            if len(s):
                res["moves"][ids] += a >= MOVE0
                log_view(ids, s, self.step(s, a))
        for k in out:
            out[k].append(res[k].cpu().numpy())

    def exact_scores(self, node: torch.Tensor, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance_km, score) with the WGS-84 geodesic the environment scores with."""
        c, cache, keys = self.d.world.cells, self.d.exact, list(zip(node.tolist(), cell.tolist()))
        for g, k in set(keys) - cache.keys():  # geopy is slow, and policies share most guesses
            cache[(g, k)] = score_guess(tuple(c[k]), tuple(self.d.latlon[g]))
        a = np.asarray([cache[key] for key in keys], dtype=float)
        return a[:, 0], a[:, 1]


# ---------------------------------------------------- scripted baselines (for check_sim)
def frontier_policy(sim: Sim, k: int) -> Callable[[State, Obs], torch.Tensor]:
    """`FrontierExplorer(k, scan=1)`."""

    def act(s: State, o: Obs) -> torch.Tensor:
        a = torch.where(o.frontier >= 0, MOVE0 + o.frontier,
                        torch.where(sim.seen_counts(s) < sim.d.n_head, RIGHT, COMMIT))
        return torch.where(s.t >= k, torch.zeros_like(a), a)

    return act


def confstop_policy(sim: Sim, tau: float, min_steps: int = 0) -> Callable[[State, Obs], torch.Tensor]:
    """`ConfidenceStop(FrontierExplorer(budget - 1, scan=1), tau)` with the Phase 1 (α, β),
    optionally walking `min_steps` steps before the rule applies."""
    inner = frontier_policy(sim, sim.budget - 1)
    return lambda s, o: torch.where((o.es_p1 >= tau) & (s.t >= min_steps), torch.zeros_like(s.t), inner(s, o))
