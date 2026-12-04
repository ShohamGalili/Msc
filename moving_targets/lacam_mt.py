"""LaCAM* for multiple moving targets (plan-while-executing, incremental).

The search follows the official LaCAM* code, lacam3 by K. Okumura
(github.com/kei18/lacam3, src/planner.cpp Planner::solve / rewrite,
src/hnode.cpp), paper: "Engineering LaCAM*", AAMAS 2024.

Every timestep:
  [L5]     targets advance one step,
  start    the agents' node gets g = 0 and lacam3's rewrite spreads the costs
           from it over the edges kept from earlier steps (g, parent, captures,
           reached-in-this-step); h and the LL tree are refreshed lazily when a
           node is taken from Open (as h and timestamps in the LaCAM version),
  LaCAM*   lacam3's loop: lower-bound pruning (f >= f(goal)), goal check,
           low-level search, PIBT, rewrite (Dijkstra) on known configurations,
           random inserts; it keeps improving the plan after the first one
           until the per-step budget is used up or Open is empty,
  [L25-27] agents execute only the first step of the best plan,
  [L28]    an agent standing on its target vanishes together with the target.

Incremental: Open, Explored, the edges between nodes (neigh), the constraint
trees and the distance tables are kept between steps.
Not taken from lacam3 (engineering add-ons, not part of LaCAM* itself):
space-utilisation paths (scatter), parallel refiners / recursive LaCAM,
the PIBT swap rule, multi-threading.
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from pycam.dist_table import DistTable
from pycam.mapf_utils import Config, Coord, Grid, get_neighbors

Pos = tuple[Coord, ...]  # full configuration, index = agent id
Key = tuple[tuple[Coord, bool], ...]  # (cell, captured) of every active agent (Explored key)
Status = Literal["SOLVED", "NO_SOLUTION", "SEARCH_LIMIT", "MAX_STEPS"]


# --------------------------------------------------------------------------
# PIBT: unchanged copy of pycam/pibt.py (branch "pibt"), so that a modified
# pibt.py in your project does not affect this algorithm.
# --------------------------------------------------------------------------
class PIBT:
    def __init__(self, dist_tables: list[DistTable], seed: int = 0) -> None:
        self.N = len(dist_tables)
        self.dist_tables = dist_tables
        self.grid = dist_tables[0].grid
        self.NIL = self.N  # "no agent"
        self.NIL_COORD: Coord = self.grid.shape  # "no cell yet"
        self.occupied_now = np.full(self.grid.shape, self.NIL, dtype=int)
        self.occupied_nxt = np.full(self.grid.shape, self.NIL, dtype=int)
        self.rng = np.random.default_rng(seed)

    def funcPIBT(self, Q_from: Config, Q_to: Config, i: int) -> bool:
        C = [Q_from[i]] + get_neighbors(self.grid, Q_from[i])
        self.rng.shuffle(C)  # random tie-breaking
        C = sorted(C, key=lambda u: self.dist_tables[i].get(u))
        for v in C:
            if self.occupied_nxt[v] != self.NIL:  # vertex collision
                continue
            j = self.occupied_now[v]
            if j != self.NIL and Q_to[j] == Q_from[i]:  # swap collision
                continue
            Q_to[i] = v
            self.occupied_nxt[v] = i
            # priority inheritance: the agent on v must move away
            if j != self.NIL and Q_to[j] == self.NIL_COORD and not self.funcPIBT(Q_from, Q_to, j):
                continue
            return True
        Q_to[i] = Q_from[i]  # failed: stay
        self.occupied_nxt[Q_from[i]] = i
        return False

    def step(self, Q_from: Config, Q_to: Config, order: list[int],
             skip: frozenset[int] = frozenset()) -> bool:
        """Fill the unset entries of Q_to; pre-set entries are constraints.
        Agents in `skip` have vanished (captured earlier in the plan): they
        occupy no cell and are not moved (only addition to the original)."""
        ok = True
        for i, (u, v) in enumerate(zip(Q_from, Q_to)):
            if i in skip:
                continue
            self.occupied_now[u] = i
            if v != self.NIL_COORD:
                if self.occupied_nxt[v] != self.NIL:  # constraints collide
                    ok = False
                    break
                j = self.occupied_now[v]
                if j != self.NIL and j != i and Q_to[j] == u:
                    ok = False
                    break
                self.occupied_nxt[v] = i
        if ok:
            for i in order:
                if Q_to[i] == self.NIL_COORD:
                    ok = self.funcPIBT(Q_from, Q_to, i)
                    if not ok:
                        break
        for i, (u, v) in enumerate(zip(Q_from, Q_to)):  # cleanup
            if i in skip:
                continue
            self.occupied_now[u] = self.NIL
            if v != self.NIL_COORD:
                self.occupied_nxt[v] = self.NIL
        return ok


# --------------------------------------------------------------------------
# search nodes
# --------------------------------------------------------------------------
@dataclass
class LowLevelNode:
    """Constraint C = <who, where>: agent who[k] must move to where[k]."""
    who: list[int] = field(default_factory=list)
    where: list[Coord] = field(default_factory=list)
    depth: int = 0

    def get_child(self, who: int, where: Coord) -> "LowLevelNode":
        return LowLevelNode(self.who + [who], self.where + [where], self.depth + 1)


@dataclass(eq=False)
class HighLevelNodeMT:
    config: Pos
    order: list[int]
    parent: Optional["HighLevelNodeMT"]
    g: int  # cost-to-come from the physical node (SOC: active agents per step)
    h: int  # admissible cost-to-go for the current targets (valid in step h_at)
    timestamp: int  # creation order (information only)
    tree: deque = field(default_factory=lambda: deque([LowLevelNode()]))
    refilled_at: int = 0  # step in which `tree` was last filled
    # agents captured on the path physical node -> this node (they have vanished here)
    done: frozenset = frozenset()
    # LaCAM*: known transitions to other nodes (edges of the search graph)
    neigh: list = field(default_factory=list)
    alive: int = -1  # step in which the node was reached from the physical node
    h_at: int = 0  # step in which h was computed (refreshed lazily)
    key: tuple = ()  # current Explored key (cell, captured) of every active agent
    priorities: list = field(default_factory=list)  # dynamic agent priorities (lacam3)


@dataclass
class MTResult:
    status: Status
    agent_traj: list[Pos]  # agent positions, t = 0..T
    target_traj: list[Pos]  # target positions, t = 0..T
    capture_time: list[Optional[int]]  # t at which agent i vanished (None = never)
    active: list[list[bool]]  # active[t][i]: agent i still on the board at t
    expansions: list[int] = field(default_factory=list)  # inner-loop iterations per step
    nodes_generated: int = 0
    waits: list[int] = field(default_factory=list)  # steps where agents waited (no plan)
    plan_cost: list[int] = field(default_factory=list)  # g of the executed plan per step
    first_cost: list[int] = field(default_factory=list)  # g of the first plan found per step

    @property
    def makespan(self) -> int:
        return len(self.agent_traj) - 1

    @property
    def sum_of_costs(self) -> int:
        """Sum of capture times (an agent never captured counts as makespan)."""
        return sum(self.makespan if c is None else c for c in self.capture_time)

    @property
    def num_captured(self) -> int:
        return sum(c is not None for c in self.capture_time)


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------
class LaCAMMovingTargets:
    def __init__(
        self,
        grid: Grid,
        starts,
        target_trajectory,
        step_time_ms: Optional[float] = 50.0,
        step_refine_iters: Optional[int] = None,
        max_expansions_per_step: int = 100_000,
        random_insert_prob1: float = 0.1,
        random_insert_prob2: float = 0.01,
        pibt_num: int = 1,
        reroot_max_nodes: Optional[int] = 100,
        wait_on_no_plan: bool = True,
        reuse_search: bool = True,
        phys_first: bool = True,
        objective: Literal["soc", "makespan"] = "soc",
        seed: int = 0,
        verbose: int = 0,
    ) -> None:
        """
        grid: True = free cell (pycam.get_grid).
        starts: start cell of every agent.
        target_trajectory: [t][i] = cell of target i at time t; after the last
            entry the targets stay put (a single entry = static targets).
        step_time_ms: anytime budget per step. After the first plan of the step
            is found, LaCAM* keeps improving it until this time is used up
            (None = no time limit).
        step_refine_iters: the same budget counted in loop iterations after the
            first plan (deterministic; None = not used). If both budgets are
            None, the search of a step runs until Open is empty (optimal plan
            over the explored graph).
        max_expansions_per_step: hard limit per step (SEARCH_LIMIT if no plan).
        random_insert_prob1: known configuration -> push the physical node
            instead of the known node with this probability (lacam3:
            RANDOM_INSERT_PROB1 = 0.1, "push H_init").
        random_insert_prob2: after a plan is known, expand a random node of
            Open instead of the top (lacam3: RANDOM_INSERT_PROB2 = 0.01).
        pibt_num: PIBT runs per successor, the one with the smallest f is kept
            (lacam3: PIBT_NUM = 10, run in parallel threads; 1 = plain PIBT).
        reroot_max_nodes: at the start of a step the rewrite from the agents'
            node settles at most this many nodes (the cheapest; None = all).
            Dropped nodes are simply generated again if needed.
        wait_on_no_plan: no plan for the current targets -> agents wait a step.
        reuse_search: False = forget Open / Explored every step (re-planning
            from scratch with the same code; baseline for experiments).
        phys_first: each step starts by expanding the physical node with a
            fresh unconstrained PIBT call ([root]), so the first plan of the
            step heads for the CURRENT targets; the kept graph is then used to
            refine it (False = continue from the top of the kept Open).
        objective: cost LaCAM* minimises (edge cost and admissible h):
            "soc"      - every pursuing agent costs 1 per move, h = sum of distances;
            "makespan" - every move costs 1, h = max of distances.
        """
        self.grid = grid
        self.starts: Pos = tuple(tuple(int(x) for x in s) for s in starts)
        self.traj = [tuple(tuple(int(x) for x in c) for c in Q) for Q in target_trajectory]
        self.N = len(self.starts)
        check_mt_input(grid, self.starts, self.traj)
        self.step_time_ms = step_time_ms
        self.step_refine_iters = step_refine_iters
        self.max_expansions_per_step = max_expansions_per_step
        self.random_insert_prob1 = random_insert_prob1
        self.random_insert_prob2 = random_insert_prob2
        self.pibt_num = max(1, pibt_num)
        self.reroot_max_nodes = reroot_max_nodes
        self._nbr: dict[Coord, frozenset] = {}
        self.wait_on_no_plan = wait_on_no_plan
        self.reuse_search = reuse_search
        self.phys_first = phys_first
        assert objective in ("soc", "makespan"), objective
        self.objective = objective
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose
        self._dist: dict[Coord, DistTable] = {}

    # ---------------------------------------------------------- helpers
    def _table(self, goal: Coord) -> DistTable:
        """Lazy BFS distance table to `goal` (cached for all steps)."""
        if goal not in self._dist:
            self._dist[goal] = DistTable(self.grid, goal)
        return self._dist[goal]

    def dist(self, goal: Coord, v: Coord) -> int:
        return int(self._table(goal).get(v))

    def count_active_agents(self, done: frozenset = frozenset()) -> int:
        """Edge cost: agents still pursuing (SOC counts each of them per step)."""
        return sum(i not in done for i in self.A)

    def edge_cost(self, done: frozenset = frozenset()) -> int:
        """Cost of one move from a node with captures `done` (see objective)."""
        if self.objective == "makespan":
            return 1 if any(i not in done for i in self.A) else 0
        return self.count_active_agents(done)

    def key(self, Q: Pos, done: frozenset = frozenset()) -> Key:
        """Explored key: cells of the active agents and which of them were captured.
        A captured agent keeps its capture cell: two nodes that differ only there
        are different nodes, since an edge into a node checks that cell."""
        return tuple((Q[i], i in done) for i in self.A)

    def compute_h(self, Q: Pos, done: frozenset = frozenset()) -> int:
        """Admissible: every pursuing agent needs at least its distance."""
        d = [self.dist(self.G[i], Q[i]) for i in self.A if i not in done]
        if self.objective == "makespan":
            return max(d, default=0)
        return sum(d)

    def is_goal(self, N: HighLevelNodeMT) -> bool:
        """Every active agent captured its target somewhere on the plan."""
        return all(i in N.done for i in self.A)

    def get_priorities(self, Q: Pos, parent: Optional[HighLevelNodeMT]) -> list[float]:
        """Dynamic priorities as in lacam3 (HNode constructor):
        root: dist / 10000; child: +1 while not on the target, else drop to the
        fractional part."""
        P = [0.0] * self.N
        for i in self.A:
            d = self.dist(self.G[i], Q[i])
            if parent is None or not parent.priorities:
                P[i] = d / 10000
            else:
                p = parent.priorities[i]
                P[i] = p + 1 if d != 0 else p - int(p)
        return P

    def get_order(self, priorities: list[float], done: frozenset = frozenset()) -> list[int]:
        """Still-pursuing agents, higher priority first (lacam3 HNode::order)."""
        order = [i for i in self.A if i not in done]
        order.sort(key=lambda i: priorities[i], reverse=True)
        return order

    def captured_in(self, Q: Pos, done: frozenset) -> frozenset:
        """`done` plus the active agents that stand on their target in Q."""
        new = [i for i in self.A if i not in done and Q[i] == self.G[i]]
        return done | frozenset(new) if new else done

    def edge_ok(self, P: Pos, Q: Pos, done: frozenset) -> bool:
        """Legal joint move P -> Q for the agents not in `done`: every agent
        stays or steps to a neighbour, no vertex / swap collision."""
        on = [i for i in self.A if i not in done]
        nbr = self._nbr
        for i in on:
            if Q[i] != P[i]:
                ns = nbr.get(P[i])
                if ns is None:
                    ns = nbr[P[i]] = frozenset(get_neighbors(self.grid, P[i]))
                if Q[i] not in ns:
                    return False
        if len({Q[i] for i in on}) < len(on):
            return False
        at = {P[i]: i for i in on}
        for i in on:
            j = at.get(Q[i])
            if j is not None and j != i and Q[j] == P[i]:
                return False
        return True

    def _active_mask(self) -> list[bool]:
        s = set(self.A)
        return [i in s for i in range(self.N)]

    # --------------------------------------------------- moving targets
    def update_goals(self) -> Pos:  # [L5]
        self.t_targets += 1
        self.G = self.traj[min(self.t_targets, len(self.traj) - 1)]
        return self.G

    def _reset_pibt(self) -> None:
        """New PIBT over the active agents, guided by the current targets."""
        if not self.A:
            return
        tables = [self._table(self.G[i]) for i in self.A]
        self.pibts = [PIBT(tables, seed=self.seed + 1000 * self.t_targets + k)
                      for k in range(self.pibt_num)]
        self.pibt = self.pibts[0]
        self.pos_in_A = {a: k for k, a in enumerate(self.A)}

    def remove_agents_reached_goals(self, G: Pos, t: int) -> list[int]:  # [L28]
        removed = [i for i in self.A if self.phys_config[i] == G[i]]
        for i in removed:
            self.capture_time[i] = t
        if removed:
            self.A = [i for i in self.A if i not in removed]
        return removed

    # ------------------------------------------ config generator [L19]
    def get_new_config(self, N: HighLevelNodeMT, C: LowLevelNode) -> Optional[Pos]:
        """PIBT step for the agents still pursuing in N, under constraint C
        (None = failed). Vanished agents block nothing and keep their cell."""
        A, pos, done = self.A, self.pos_in_A, N.done
        Q_from = Config([N.config[i] for i in A])
        Q_to = Config([N.config[i] if i in done else self.pibt.NIL_COORD for i in A])
        for who, where in zip(C.who, C.where):
            if who in pos and who not in done:
                Q_to[pos[who]] = where
        order = [pos[i] for i in N.order if i in pos and i not in done]
        if len(order) + len(done & set(A)) < len(A):  # order made in an earlier step
            listed = set(order)
            order += [k for k, i in enumerate(A) if i not in done and k not in listed]
        skip = frozenset(pos[i] for i in done if i in pos)
        best, best_h = None, None
        for pibt in self.pibts:  # lacam3: PIBT_NUM candidates, smallest f wins
            Q_try = Config(list(Q_to))
            if not pibt.step(Q_from, Q_try, order, skip):
                continue
            Q = list(N.config)
            for k, i in enumerate(A):
                Q[i] = Q_try[k]
            Q = tuple(Q)
            if len(self.pibts) == 1:
                return Q
            h = self.compute_h(Q, self.captured_in(Q, done))  # edge cost is the same for all
            if best is None or h < best_h:
                best, best_h = Q, h
        return best

    # ------------------------------------------- incremental part
    def start_step(self) -> None:
        """Start of every step: the agents' node becomes the root (g = 0) and
        REWRITE (lacam3) spreads the costs from it over the known edges: g,
        parent, captures (done) and alive = reached in this step. Everything
        else (h, LL tree) is refreshed lazily when a node is taken from Open."""
        step, root = self.current_iteration, self.phys_node
        root.g, root.parent, root.done, root.alive = 0, None, frozenset(), step
        root.key = self.key(root.config, root.done)
        self.N_goal = None
        self.Explored[root.key] = root
        self.rewrite(root, None, limit=self.reroot_max_nodes)
        if not any(n is root for n in self.Open):  # safety net: physical node at the bottom
            self.Open.insert(0, root)
        if self.phys_first and step > 1:  # first expansion of the step: from where the agents stand
            root.tree.appendleft(LowLevelNode())
            root.order = self.get_order(root.priorities, root.done)
            self.Open.append(root)

    def h_of(self, N: HighLevelNodeMT) -> int:
        """h for the current targets, recomputed once per step (lazy)."""
        if N.h_at != self.current_iteration:
            N.h, N.h_at = self.compute_h(N.config, N.done), self.current_iteration
        return N.h

    def refresh(self, N: HighLevelNodeMT) -> None:
        """Lazy update of a node taken from Open: h for the current targets, and a
        new LL tree if the agents still pursuing in N changed (else some moves of
        an agent that pursues again would never be generated)."""
        self.h_of(N)
        if set(N.order) != {i for i in self.A if i not in N.done}:
            N.tree = deque([LowLevelNode()])
            N.order = self.get_order(N.priorities, N.done)
            N.refilled_at = self.current_iteration

    def rewrite(self, H_from: HighLevelNodeMT, H_to: Optional[HighLevelNodeMT] = None,
                limit: Optional[int] = None) -> None:
        """lacam3 Planner::rewrite: add the edge H_from -> H_to (if given), then
        Dijkstra from H_from over the known edges. A node gets a new g, parent and
        captures if the path through n is cheaper or it was not reached yet in
        this step. Moving targets: legal moves only, never back into the
        physical node, many goal nodes (keep the cheapest)."""
        step = self.current_iteration
        if H_to is not None and all(m is not H_to for m in H_from.neigh):
            H_from.neigh.append(H_to)
        heap, cnt, settled = [(H_from.g, 0, H_from)], 1, 0
        while heap:
            g0, _, n = heapq.heappop(heap)
            if g0 > n.g:
                continue  # a cheaper path to n was found meanwhile
            settled += 1
            if limit is not None and settled > limit:
                break  # keep only the part of the graph near the agents
            if self.is_goal(n):
                continue  # nothing is pursued after a goal
            g = n.g + self.edge_cost(n.done)
            for m in n.neigh:
                if m is self.phys_node or (m.alive == step and g >= m.g):
                    continue
                if not self.edge_ok(n.config, m.config, n.done):
                    continue
                done = self.captured_in(m.config, n.done)
                if done != m.done or self.Explored.get(m.key) is not m:
                    m.done, m.key = done, self.key(m.config, done)
                    old = self.Explored.get(m.key)
                    if old is None or old.alive != step or g <= old.g or old.key != m.key:
                        self.Explored[m.key] = m
                m.g, m.parent, m.alive = g, n, step
                heapq.heappush(heap, (g, cnt, m))
                cnt += 1
                if self.is_goal(m) and (self.N_goal is None or g < self.N_goal.g):
                    self.N_goal = m  # moving targets: many goal nodes, keep the cheapest
                if H_to is not None and self.N_goal is not None and g + self.h_of(m) < self.N_goal.g:
                    self.Open.append(m)  # may improve the plan (search only)

    def backtrack(self, N: HighLevelNodeMT) -> list[HighLevelNodeMT]:
        """Plan: nodes from the physical node to N."""
        path = [N]
        while path[-1] is not self.phys_node:
            path.append(path[-1].parent)
        return path[::-1]

    def execute_physical_step(self, node: HighLevelNodeMT) -> None:  # [L26-27]
        self.phys_node = node
        new = list(self.phys_config)
        for i in self.A:  # vanished agents do not move
            new[i] = node.config[i]
        self.phys_config = tuple(new)

    # ----------------------------------------------- one step of LaCAM*
    def search_step(self) -> tuple[Optional[HighLevelNodeMT], int, Optional[int], bool]:
        """One step = lacam3 Planner::solve on the kept graph, stopped by
        the per-step budget. Returns (goal node, iterations, g of the first
        plan, hit the hard limit without a plan)."""
        step = self.current_iteration
        t0 = time.perf_counter()
        exp = refine = 0
        first = self.N_goal.g if self.N_goal is not None else None
        while self.Open:
            if exp >= self.max_expansions_per_step:
                return self.N_goal, exp, first, self.N_goal is None
            if self.N_goal is not None:  # anytime budget, only once a plan exists
                if self.step_time_ms is not None and \
                        (time.perf_counter() - t0) * 1000 >= self.step_time_ms:
                    break
                if self.step_refine_iters is not None and refine >= self.step_refine_iters:
                    break
                refine += 1
            exp += 1

            H = self.Open[-1]  # do not pop here
            # random insert after the first plan (lacam3: RANDOM_INSERT_PROB2)
            if self.N_goal is not None and self.rng.random() < self.random_insert_prob2:
                H = self.Open[int(self.rng.integers(len(self.Open)))]

            # moving targets: node not reached from the agents in this step
            if H.alive != step:
                self.Open.pop()
                continue
            self.refresh(H)  # lazy: h for the current targets, LL tree

            # lower bound check (lacam3: f >= f(goal) -> pop front)
            if self.N_goal is not None and H.g + H.h >= self.N_goal.g:
                self.Open.pop()
                continue

            # goal check (lacam3: only until the first plan, then continue)
            if self.N_goal is None and self.is_goal(H):
                self.N_goal = H
                first = H.g
                continue

            # low-level search; moving targets: refill a used-up tree once per step
            if not H.tree:
                if H.refilled_at < step:
                    H.tree = deque([LowLevelNode()])
                    H.order = self.get_order(H.priorities, H.done)
                    H.refilled_at = step
                    continue
                self.Open.pop()
                continue
            C = H.tree.popleft()  # lacam3 HNode::get_next_lowlevel_node
            if C.depth < len(H.order):
                i = H.order[C.depth]
                v = H.config[i]
                cands = get_neighbors(self.grid, v) + [v]
                self.rng.shuffle(cands)
                for u in cands:
                    H.tree.append(C.get_child(i, u))

            # create a successor
            Q_new = self.get_new_config(H, C)
            if Q_new is None:
                continue
            done_new = self.captured_in(Q_new, H.done)
            k = self.key(Q_new, done_new)
            known = self.Explored.get(k)
            if known is not None and (known.alive != step or known.key != k):
                known = None  # not reached in this step (or changed): a fresh node is created
            if known is not None:  # known configuration
                self.rewrite(H, known)
                if self.rng.random() >= self.random_insert_prob1:
                    self.Open.append(known)  # usual
                else:
                    self.Open.append(self.phys_node)  # sometimes (lacam3: H_init)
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
        return self.N_goal, exp, first, False

    # ------------------------------------------------------------ main
    def run(self, max_steps: int = 1000) -> MTResult:
        self.global_timestamp = 1
        self.nodes_generated = 0
        self.A: list[int] = list(range(self.N))
        self.capture_time: list[Optional[int]] = [None] * self.N
        self.t_targets = 0
        self.G: Pos = self.traj[0]
        self.current_iteration = 1

        S = self.starts
        self.phys_config: Pos = S
        agent_traj, target_traj = [S], [self.G]
        active = [[True] * self.N]
        expansions_log: list[int] = []
        waits: list[int] = []
        plan_cost: list[int] = []
        first_cost: list[int] = []
        self.remove_agents_reached_goals(self.G, 0)  # agents starting on a target
        active[0] = self._active_mask()

        prio = self.get_priorities(S, None)
        N_init = HighLevelNodeMT(S, self.get_order(prio), None, 0, 0, self.global_timestamp,
                                 refilled_at=self.current_iteration, alive=self.current_iteration,
                                 priorities=prio)
        self.global_timestamp += 1
        self.nodes_generated += 1
        self.phys_node = N_init
        self.Open: list[HighLevelNodeMT] = [N_init]
        self.Explored: dict[Key, HighLevelNodeMT] = {}

        def result(status: Status) -> MTResult:
            return MTResult(status, agent_traj, target_traj, self.capture_time, active,
                            expansions_log, self.nodes_generated, waits, plan_cost, first_cost)

        t = 0
        while self.A:  # [L4]
            if t >= max_steps:
                return result("MAX_STEPS")
            if t > 0:  # [L5] targets move
                self.update_goals()
                prev = target_traj[-1]
                target_traj[-1] = tuple(self.G[i] if i in self.A else prev[i]
                                        for i in range(self.N))
                self.remove_agents_reached_goals(self.G, t)  # target stepped onto its pursuer
                active[-1] = self._active_mask()
                if not self.A:
                    break
                self.current_iteration += 1
                if not self.reuse_search:  # baseline: start a new search tree
                    self.phys_node = HighLevelNodeMT(
                        self.phys_config, [], None, 0, 0, self.global_timestamp,
                        refilled_at=self.current_iteration - 1)
                    self.global_timestamp += 1
                    self.Open = [self.phys_node]
            self._reset_pibt()
            if not self.reuse_search and t > 0:
                self.phys_node.priorities = self.get_priorities(self.phys_config, None)
                self.phys_node.order = self.get_order(self.phys_node.priorities)
            self.start_step()

            goal, exp, first, limit = self.search_step()
            expansions_log.append(exp)
            if limit:
                return result("SEARCH_LIMIT")
            if goal is None:  # no plan for the current targets
                if not (self.wait_on_no_plan and self.t_targets < len(self.traj) - 1):
                    return result("NO_SOLUTION")
                waits.append(t)
                t += 1
                agent_traj.append(self.phys_config)
                target_traj.append(self.G)
                active.append(self._active_mask())
                continue

            first_cost.append(first if first is not None else goal.g)
            plan_cost.append(goal.g)
            path = self.backtrack(goal)
            self.execute_physical_step(path[1] if len(path) > 1 else path[0])
            t += 1
            agent_traj.append(self.phys_config)
            target_traj.append(self.G)  # placeholder, overwritten after [L5]
            active.append(self._active_mask())
            if self.verbose:
                print(f"t={t:4d} active={len(self.A):3d} plan={len(path) - 1:4d} "
                      f"first_g={first} best_g={goal.g} exp={exp:6d} |Open|={len(self.Open)}")
            self.remove_agents_reached_goals(self.G, t)  # [L28]
            active[-1] = self._active_mask()
        return result("SOLVED")


# --------------------------------------------------------------------------
# input check
# --------------------------------------------------------------------------
def check_mt_input(grid: Grid, starts, traj) -> None:
    """Raise ValueError on an invalid instance.

    Starts: inside the grid, on free cells, all different.
    Trajectory: at least one entry, one target per agent in every entry, every
    target inside the grid and on a free cell. Between two entries every
    target either stays or moves to a free 4-neighbour (no jumps, no moving
    through obstacles) - the same rule as the agents. Targets may share a cell
    (only the generator guarantees collision-free targets).
    """
    H, W = grid.shape

    def free(c) -> bool:
        return 0 <= c[0] < H and 0 <= c[1] < W and bool(grid[c[0], c[1]])

    for i, s in enumerate(starts):
        if not free(s):
            raise ValueError(f"agent {i} starts at {s}: outside the map or on an obstacle")
    if len(set(starts)) < len(starts):
        dup = sorted({s for s in starts if list(starts).count(s) > 1})
        raise ValueError(f"several agents start on the same cell: {dup}")
    if len(traj) == 0:
        raise ValueError("empty target trajectory (need at least one entry)")
    for t, Q in enumerate(traj):
        if len(Q) != len(starts):
            raise ValueError(f"trajectory at t={t} has {len(Q)} targets for {len(starts)} agents")
        for i, c in enumerate(Q):
            if not free(c):
                raise ValueError(f"target {i} at t={t} is at {c}: outside the map or on an obstacle")
    check_target_moves(grid, traj)


def check_target_moves(grid: Grid, traj) -> None:
    """Raise ValueError if a target makes an illegal move.

    Legal move from t-1 to t: stay in place, or step to a free 4-neighbour.
    Anything else (a jump of 2+ cells, a diagonal step, a move through an
    obstacle) is rejected with the target, the time and both cells.
    """
    for t in range(1, len(traj)):
        for i, (u, v) in enumerate(zip(traj[t - 1], traj[t])):
            u, v = tuple(u), tuple(v)
            if v != u and v not in get_neighbors(grid, u):
                raise ValueError(
                    f"illegal target move: target {i} moves {u} -> {v} at t={t} "
                    "(a target may only stay or step to a free neighbouring cell)"
                )


# --------------------------------------------------------------------------
# independent check of an executed run
# --------------------------------------------------------------------------
def validate_mt_result(grid: Grid, starts, res: MTResult) -> None:
    """Raise AssertionError if the run is invalid: wrong / colliding start, cell
    off the map, illegal move, vertex / swap collision, fake capture, or an
    active agent left on its target."""
    A, T, n = res.agent_traj, res.target_traj, len(starts)
    assert tuple(A[0]) == tuple(starts), "wrong start"
    H, W = grid.shape
    for i, c in enumerate(A[0]):  # t = 0: every agent on a free cell, no two on one cell
        assert 0 <= c[0] < H and 0 <= c[1] < W and grid[c[0], c[1]], \
            f"agent {i} starts off the map or on an obstacle at {c}"
    assert len(set(A[0])) == n, "vertex collision at t=0 (agents share a start cell)"
    for t in range(1, len(A)):
        on = [i for i in range(n) if res.active[t - 1][i]]
        for i in on:
            assert A[t][i] == A[t - 1][i] or A[t][i] in get_neighbors(grid, A[t - 1][i]), \
                f"agent {i} jumps at t={t}"
        for a in range(len(on)):
            for b in range(a + 1, len(on)):
                i, j = on[a], on[b]
                assert A[t][i] != A[t][j], f"vertex collision {i},{j} at t={t}"
                assert not (A[t][i] == A[t - 1][j] and A[t][j] == A[t - 1][i]), \
                    f"swap collision {i},{j} at t={t}"
    for i, c in enumerate(res.capture_time):
        if c is not None:
            assert A[c][i] == T[c][i], f"agent {i}: capture at t={c} is not real"
            assert not any(res.active[s][i] for s in range(c, len(A))), \
                f"agent {i} active after capture"
        for s in range(len(A)):
            if res.active[s][i]:
                assert A[s][i] != T[s][i], f"agent {i} on its target at t={s} but not removed"
    if res.status == "SOLVED":
        assert res.num_captured == n, "SOLVED but not all agents captured"


def is_valid_mt_result(grid: Grid, starts, res: MTResult) -> bool:
    try:
        validate_mt_result(grid, starts, res)
        return True
    except AssertionError as e:
        print("INVALID:", e)
        return False


def _reachable(grid: Grid, start: Coord) -> set[Coord]:
    seen, stack = {start}, [start]
    while stack:
        v = stack.pop()
        for u in get_neighbors(grid, v):
            if u not in seen:
                seen.add(u)
                stack.append(u)
    return seen


def check_mt_result(grid: Grid, starts, res: MTResult) -> tuple[bool, str]:
    """Final verdict of a run: (passed, reason).

    PASSED : valid paths and SOLVED, or NO_SOLUTION that is proven, i.e. some
             remaining agent's target is in a region the agent can never reach
             (targets move only to neighbouring cells, so they never leave it).
    FAILED : invalid paths, NO_SOLUTION that cannot be proven this way,
             SEARCH_LIMIT or MAX_STEPS.
    """
    try:
        validate_mt_result(grid, starts, res)
    except AssertionError as e:
        return False, f"invalid paths: {e}"
    if res.status == "SOLVED":
        return True, "all targets captured"
    if res.status == "NO_SOLUTION":
        A, T, on = res.agent_traj[-1], res.target_traj[-1], res.active[-1]
        cut = [i for i in range(len(starts)) if on[i] and T[i] not in _reachable(grid, A[i])]
        if cut:
            return True, f"proven: target of agent(s) {cut} is in an unreachable region"
        return False, "NO_SOLUTION not proven (all targets are reachable)"
    return False, f"did not finish ({res.status})"
