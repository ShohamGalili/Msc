"""Does incremental LaCAM* converge to the optimum? Small instances, exact oracle.

Oracle = exhaustive search over joint states (positions of the agents still
pursuing; a captured agent vanishes). Targets are frozen, exactly like inside
one planning step:
  makespan: BFS, every move costs 1        -> fewest moves until all captured
  soc     : Dijkstra, a move costs #pursuing -> smallest sum of capture times

Checks
  E1 static targets: plan of the first step vs the oracle, for a growing
     refinement budget (anytime -> converges), and the executed run with an
     unlimited budget.
  E2 moving targets: at every step, the plan for the CURRENT targets vs the
     oracle from where the agents stand (unlimited budget).

    uv run python moving_targets/opt_check.py --objective makespan
"""
from __future__ import annotations

import argparse
import heapq
import itertools
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lacam_mt import LaCAMMovingTargets  # noqa: E402
from pycam.mapf_utils import get_neighbors  # noqa: E402


# ------------------------------------------------------------------ oracle
def optimum(grid, pos, goals, objective):
    """pos/goals: dict agent -> cell (agents still pursuing). Frozen targets."""
    agents = sorted(pos)
    start = tuple(None if pos[i] == goals[i] else pos[i] for i in agents)
    if all(v is None for v in start):
        return 0
    nbr = {}

    def moves(v):
        if v not in nbr:
            nbr[v] = [v] + list(get_neighbors(grid, v))
        return nbr[v]

    def succ(S):
        on = [k for k, v in enumerate(S) if v is not None]
        for choice in itertools.product(*(moves(S[k]) for k in on)):
            if len(set(choice)) < len(choice):
                continue  # vertex collision
            if any(choice[a] == S[on[b]] and choice[b] == S[on[a]]
                   for a in range(len(on)) for b in range(a + 1, len(on))):
                continue  # swap collision
            T = list(S)
            for k, c in zip(on, choice):
                T[k] = None if c == goals[agents[k]] else c  # captured -> vanish
            yield tuple(T), len(on)

    dist = {start: 0}
    cnt = itertools.count()
    pq = [(0, next(cnt), start)]
    while pq:
        d, _, S = heapq.heappop(pq)
        if d > dist[S]:
            continue
        if all(v is None for v in S):
            return d
        for T, n_on in succ(S):
            nd = d + (1 if objective == "makespan" else n_on)
            if nd < dist.get(T, 1 << 60):
                dist[T] = nd
                heapq.heappush(pq, (nd, next(cnt), T))
    return None  # unsolvable


# ------------------------------------------------------------- instances
def instance(H, W, n, p_block, steps, seed):
    """Random connected grid, distinct starts/targets, random target walk."""
    r = random.Random(seed * 7919 + H * 31 + W * 17 + n)
    for _ in range(500):
        g = np.array([[r.random() >= p_block for _ in range(W)] for _ in range(H)])
        free = [tuple(map(int, c)) for c in np.argwhere(g)]
        if len(free) < 2 * n + 1:
            continue
        seen, q = {free[0]}, deque([free[0]])
        while q:
            v = q.popleft()
            for u in get_neighbors(g, v):
                if u not in seen:
                    seen.add(u)
                    q.append(u)
        if len(seen) == len(free):
            break
    pts = r.sample(free, 2 * n)
    starts, tg = pts[:n], pts[n:]
    traj = [tuple(tg)]
    for _ in range(steps):  # each target: stay or step to a free neighbour, no collisions
        cur = list(traj[-1])
        for i in r.sample(range(n), n):
            opts = [cur[i]] + list(get_neighbors(g, cur[i]))
            r.shuffle(opts)
            others = set(cur[:i] + cur[i + 1:])
            cur[i] = next(c for c in opts if c not in others)
        traj.append(tuple(cur))
    return g, starts, traj


SIZES = [(3, 3, 2), (3, 4, 2), (4, 4, 2), (3, 4, 3), (4, 4, 3)]


class Probe(LaCAMMovingTargets):
    """Records, for every step, the plan cost and the oracle for that step."""

    def search_step(self):
        out = super().search_step()
        goal = out[0]
        pos = {i: self.phys_config[i] for i in self.A}
        goals = {i: self.G[i] for i in self.A}
        self.probe.append((goal.g if goal is not None else None,
                           optimum(self.grid, pos, goals, self.objective),
                           len(self.Open) == 0))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=["makespan", "soc"], default="makespan")
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--kept", type=int, default=None,
                    help="reroot_max_nodes (default: None = all; the solver's default is 100)")
    ap.add_argument("--big", action="store_true", help="also 5x5 maps with 3 agents")
    a = ap.parse_args()
    obj = a.objective
    sizes = SIZES + ([(5, 5, 3)] if a.big else [])
    full = dict(step_time_ms=None, step_refine_iters=None, reroot_max_nodes=a.kept,
                max_expansions_per_step=10**7, objective=obj)

    # ---- E1: static targets, anytime convergence of the first plan
    budgets = [0, 1, 2, 5, 10, 20, 50, 100, None]
    rows, n_inst = {b: [0, 0, 0.0] for b in budgets}, 0
    exec_ok = exec_n = 0
    for (H, W, n), seed in itertools.product(sizes, range(a.seeds)):
        g, s, traj = instance(H, W, n, 0.15, 0, seed)
        opt = optimum(g, dict(enumerate(s)), dict(enumerate(traj[0])), obj)
        if opt is None:
            continue
        n_inst += 1
        for b in budgets:
            kw = dict(full, step_refine_iters=b)
            sol = LaCAMMovingTargets(g, s, traj, seed=seed, **kw)
            res = sol.run(200)
            got = res.plan_cost[0] if res.plan_cost else None
            rows[b][0] += got == opt
            rows[b][1] += 1
            rows[b][2] += (got - opt) / max(opt, 1) if got is not None else 1.0
            if b is None:  # executed run, unlimited budget
                real = res.makespan if obj == "makespan" else res.sum_of_costs
                exec_ok += res.status == "SOLVED" and real == opt
                exec_n += 1
    print(f"objective = {obj}\n")
    print(f"E1 static targets, {n_inst} instances (2-3 agents, maps up to {'5x5' if a.big else '4x4'}), "
          f"kept nodes = {a.kept or 'all'}")
    print(f"{'budget after 1st plan':>22s} {'optimal':>9s} {'mean gap':>9s}")
    for b in budgets:
        ok, tot, gap = rows[b]
        lab = "until Open empty" if b is None else f"{b} iterations"
        print(f"{lab:>22s} {ok:4d}/{tot:<4d} {100 * gap / tot:8.1f}%")
    print(f"executed run (unlimited budget) optimal: {exec_ok}/{exec_n}\n")

    # ---- E2: moving targets, every step vs the oracle for the current targets
    steps_ok = steps_n = exhausted = 0
    for (H, W, n), seed in itertools.product(sizes, range(a.seeds)):
        g, s, traj = instance(H, W, n, 0.15, 12, seed)
        P = Probe(g, s, traj, seed=seed, **full)
        P.probe = []
        P.run(100)
        for got, opt, empty in P.probe:
            if opt is None:
                continue
            steps_n += 1
            steps_ok += got == opt
            exhausted += empty
    print(f"E2 moving targets: steps whose plan is optimal for the current targets: "
          f"{steps_ok}/{steps_n} (Open exhausted in {exhausted}/{steps_n})")


if __name__ == "__main__":
    main()
