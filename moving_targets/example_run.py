"""Run example for the advisor meeting: incremental LaCAM* for moving targets,
2 agents on a 3x4 map, printed step by step.

    uv run python moving_targets/example_run.py

TraceLaCAM only adds printing: search_step is the same code as in lacam_mt.py
(main() checks that the result equals the plain solver).
Cells are numbered row by row: cell = row * 4 + col. 'x' = captured (vanished).
"""
from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lacam_mt import LaCAMMovingTargets, HighLevelNodeMT, LowLevelNode, get_neighbors  # noqa: E402


class TraceLaCAM(LaCAMMovingTargets):
    def __init__(self, *a, W=4, names="AB", **k):
        super().__init__(*a, **k)
        self.W, self.names, self.log = W, names, []

    # ---- printing helpers
    def cell(self, v):
        return v[0] * self.W + v[1]

    def nm(self, N):
        return f"N{N.timestamp}"

    def cfg(self, Q, done=frozenset()):
        return "(" + ",".join("x" if (i in done or i not in self.A) else str(self.cell(Q[i]))
                              for i in range(self.N)) + ")"

    def cons(self, C):
        return ", ".join(f"{self.names[w]}->{self.cell(c)}" for w, c in zip(C.who, C.where)) or "{}"

    def node_str(self, N):
        return f"{self.nm(N)}{self.cfg(N.config, N.done)}"

    def snapshot(self):
        cur = self.current_iteration
        nodes = {}
        seen = {}
        for n in list(self.Explored.values()) + [self.phys_node]:
            seen[id(n)] = n
        for n in list(seen.values()):
            for m in n.neigh:
                seen.setdefault(id(m), m)
        for n in seen.values():
            nodes[self.nm(n)] = dict(cfg=self.cfg(n.config, n.done), g=n.g, h=self.h_of(n) if n.alive == cur else n.h,
                                    alive=n.alive == cur, goal=self.is_goal(n) and n.alive == cur,
                                    parent=self.nm(n.parent) if n.parent else None, ts=n.timestamp)
        edges = sorted({tuple(sorted([self.nm(n), self.nm(m)], key=lambda x: int(x[1:])))
                        for n in seen.values() for m in n.neigh})
        return dict(nodes=nodes, edges=edges)

    # ---- hooks
    def _reset_pibt(self):
        super()._reset_pibt()
        self.log.append(dict(step=self.current_iteration, t=len(self.log),
                             agents={self.names[i]: self.cell(self.phys_config[i]) for i in self.A},
                             targets={self.names[i]: self.cell(self.G[i]) for i in self.A},
                             iters=[]))

    def start_step(self):
        super().start_step()
        snap = self.snapshot()
        self.log[-1]["start"] = dict(
            root=self.node_str(self.phys_node),
            nodes=snap["nodes"],
            goal=(self.node_str(self.N_goal), self.N_goal.g) if self.N_goal else None,
            open=[self.nm(n) for n in self.Open])

    def rewrite(self, H_from, H_to=None, limit=None):
        nodes = list({id(n): n for n in self.Explored.values()}.values())
        g0 = {id(n): (n.g, n.parent, n.alive) for n in nodes}
        super().rewrite(H_from, H_to, limit)
        if H_to is None:
            return None
        return [f"{self.nm(n)}: g {g0[id(n)][0]}->{n.g}, parent "
                f"{self.nm(g0[id(n)][1]) if g0[id(n)][1] else '-'}->{self.nm(n.parent)}"
                for n in nodes if g0[id(n)][0] != n.g and g0[id(n)][2] == n.alive]

    def backtrack(self, N):
        self.log[-1]["graph"] = self.snapshot()
        self.log[-1]["open_end"] = [self.nm(n) for n in self.Open]
        p = super().backtrack(N)
        self.log[-1]["plan"] = [self.node_str(n) for n in p]
        self.log[-1]["plan_g"] = N.g
        return p

    def search_step(self) -> tuple[Optional[HighLevelNodeMT], int, Optional[int], bool]:
        """One step = lacam3 Planner::solve on the kept graph, stopped by
        the per-step budget. Returns (goal node, iterations, g of the first
        plan, hit the hard limit without a plan)."""
        step = self.current_iteration
        t0 = time.perf_counter()
        exp = refine = 0
        first = self.N_goal.g if self.N_goal is not None else None
        it = self.log[-1]["iters"]
        while self.Open:
            if exp >= self.max_expansions_per_step:
                return self.N_goal, exp, first, self.N_goal is None
            if self.N_goal is not None:  # anytime budget, only once a plan exists
                if self.step_time_ms is not None and \
                        (time.perf_counter() - t0) * 1000 >= self.step_time_ms:
                    it.append(dict(kind="budget"))
                    break
                if self.step_refine_iters is not None and refine >= self.step_refine_iters:
                    it.append(dict(kind="budget"))
                    break
                refine += 1
            exp += 1

            H = self.Open[-1]  # do not pop here
            # random insert after the first plan (lacam3: RANDOM_INSERT_PROB2)
            rnd = False
            if self.N_goal is not None and self.rng.random() < self.random_insert_prob2:
                H = self.Open[int(self.rng.integers(len(self.Open)))]
                rnd = True
            e = dict(k=exp, node=self.node_str(H), rnd=rnd, open=[self.nm(n) for n in self.Open])
            it.append(e)

            # moving targets: node not reached from the agents in this step
            if H.alive != step:
                self.Open.pop()
                e["kind"] = "dead"
                continue
            old_h, old_order = H.h_at, list(H.order)
            self.refresh(H)  # lazy: h for the current targets, LL tree
            e["g"], e["h"] = H.g, H.h
            e["refresh_h"] = old_h != step
            e["reset_tree"] = old_order != H.order and H.refilled_at == step

            # lower bound check (lacam3: f >= f(goal) -> pop front)
            if self.N_goal is not None and H.g + H.h >= self.N_goal.g:
                self.Open.pop()
                e["kind"] = "lb"
                e["goal_g"] = self.N_goal.g
                continue

            # goal check (lacam3: only until the first plan, then continue)
            if self.N_goal is None and self.is_goal(H):
                self.N_goal = H
                first = H.g
                e["kind"] = "goal"
                continue

            # low-level search; moving targets: refill a used-up tree once per step
            if not H.tree:
                if H.refilled_at < step:
                    H.tree = deque([LowLevelNode()])
                    H.order = self.get_order(H.priorities, H.done)
                    H.refilled_at = step
                    e["kind"] = "refill"
                    continue
                self.Open.pop()
                e["kind"] = "exhausted"
                continue
            C = H.tree.popleft()  # lacam3 HNode::get_next_lowlevel_node
            e["C"] = self.cons(C)
            if C.depth < len(H.order):
                i = H.order[C.depth]
                v = H.config[i]
                cands = get_neighbors(self.grid, v) + [v]
                self.rng.shuffle(cands)
                for u in cands:
                    H.tree.append(C.get_child(i, u))
                e["children"] = f"{self.names[i]} in {{{','.join(str(self.cell(u)) for u in cands)}}}"

            # create a successor
            Q_new = self.get_new_config(H, C)
            if Q_new is None:
                e["kind"] = "pibt_fail"
                continue
            done_new = self.captured_in(Q_new, H.done)
            k = self.key(Q_new, done_new)
            known = self.Explored.get(k)
            if known is not None and (known.alive != step or known.key != k):
                known = None  # not reached in this step (or changed): a fresh node is created
            e["Q"] = self.cfg(Q_new, done_new)
            if known is not None:  # known configuration
                e["kind"] = "known"
                e["known"] = self.node_str(known)
                e["rewrite"] = self.rewrite(H, known)
                if self.rng.random() >= self.random_insert_prob1:
                    self.Open.append(known)  # usual
                    e["push"] = self.nm(known)
                else:
                    self.Open.append(self.phys_node)  # sometimes (lacam3: H_init)
                    e["push"] = self.nm(self.phys_node) + " (p1)"
            else:  # new one -> insert
                prio = self.get_priorities(Q_new, H)
                H_new = HighLevelNodeMT(
                    Q_new, self.get_order(prio, done_new), H,
                    H.g + self.edge_cost(H.done),
                    self.compute_h(Q_new, done_new), self.global_timestamp,
                    refilled_at=step, done=done_new, alive=step, priorities=prio, h_at=step, key=k)
                H_new.neigh.append(H)  # lacam3: neighbours in both directions
                H.neigh.append(H_new)
                self.global_timestamp += 1
                self.nodes_generated += 1
                self.Open.append(H_new)
                self.Explored[k] = H_new
                if self.N_goal is not None and self.is_goal(H_new) and H_new.g < self.N_goal.g:
                    self.N_goal = H_new  # moving targets: a cheaper goal node
                e["kind"] = "new"
                e["new"] = self.node_str(H_new)
                e["ng"], e["nh"] = H_new.g, H_new.h
        return self.N_goal, exp, first, False

KIND = {"new": "new node", "known": "known config -> REWRITE", "goal": "goal found (first plan)",
        "lb": "pop: f >= g(goal) (lower bound)", "dead": "pop: not reached in this step",
        "refill": "refill tree", "exhausted": "pop: tree used up", "pibt_fail": "PIBT failed"}


def instance():
    W = 4
    grid = np.array([[0, 0, 1, 0],
                     [1, 1, 1, 1],
                     [1, 1, 1, 1]], dtype=bool)  # cells 0, 1, 3 are blocked
    rc = lambda c: (c // W, c % W)  # noqa: E731
    starts = [rc(2), rc(7)]  # A, B
    traj = [tuple(map(rc, t)) for t in [[11, 4], [11, 5], [10, 5], [9, 4]]]  # targets of A, B per t
    return grid, starts, traj


KW = dict(step_time_ms=None, step_refine_iters=3, seed=37)


def main():
    grid, starts, traj = instance()
    T = TraceLaCAM(grid, starts, traj, **KW)
    res = T.run(30)
    plain = LaCAMMovingTargets(grid, starts, traj, **KW).run(30)
    assert plain.agent_traj == res.agent_traj, "trace differs from lacam_mt.py"

    for x in T.log:
        print(f"\n=== step {x['step']} (t={x['t']})  agents {x['agents']}  targets {x['targets']}")
        st = x["start"]
        print(f"START: {st['root']} g=0, REWRITE from it; goal already in graph: {st['goal']}")
        for name, v in sorted(st["nodes"].items(), key=lambda a: a[1]["ts"]):
            if v["alive"]:
                print(f"    {name}{v['cfg']:8s} g={v['g']:<3d} parent={v['parent'] or '-'}")
        dead = [n for n, v in st["nodes"].items() if not v["alive"]]
        if dead:
            print(f"    not reached in this step: {sorted(dead, key=lambda s: int(s[1:]))}")
        print(f"    Open (bottom -> top): {st['open']}")
        for e in x["iters"]:
            if e.get("kind") == "budget":
                print("  budget used up -> stop")
                continue
            s = f"  {e['k']:2d}. top={e['node']:12s}"
            if "g" in e:
                s += f" f={e['g']}+{e['h']}"
            s += f"  {KIND[e['kind']]}"
            if e.get("reset_tree"):
                s += " (LL tree restarted)"
            if "C" in e:
                s += f" | C: {e['C']} -> {e.get('Q', '-')}"
            if e.get("new"):
                s += f" => {e['new']} g={e['ng']} h={e['nh']}"
            if e.get("known"):
                s += f" = {e['known']}; rewrite: {e['rewrite'] or 'no change'}; push {e['push']}"
            print(s)
        print(f"  plan (g={x['plan_g']}): {' -> '.join(x['plan'])}   execute only the first move")
    print(f"\nstatus={res.status} capture times A={res.capture_time[0]} B={res.capture_time[1]} "
          f"SOC={res.sum_of_costs} makespan={res.makespan}")


if __name__ == "__main__":
    main()
