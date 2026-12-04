"""Stage 1: small maps and edge cases (no map files needed).

    pytest moving_targets/test_small.py -v

Every run is checked by the independent validator. On random small instances
an exact BFS oracle also checks every plan the search returns (legal, ends on
the goal) and confirms that every NO_SOLUTION is real.
"""

import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pycam.mapf_utils import get_neighbors  # noqa: E402
from generate_moving_targets import check_collisions, pibt_random_step  # noqa: E402
from lacam_mt import LaCAMMovingTargets, validate_mt_result  # noqa: E402


def grid_from(rows):
    """Grid from strings: '.' free, '@' obstacle."""
    return np.array([[c == "." for c in r] for r in rows])


def solve(grid, starts, traj, max_steps=200, **kw):
    res = LaCAMMovingTargets(grid, starts, traj, **kw).run(max_steps=max_steps)
    validate_mt_result(grid, starts, res)
    return res


# ------------------------------------------------------------------ oracle
def joint_moves(g, Q):
    """All collision-free joint moves from Q (stay or move to a neighbour)."""
    out, stack = [], [((), set())]
    while stack:
        part, used = stack.pop()
        k = len(part)
        if k == len(Q):
            out.append(part)
            continue
        for u in [Q[k]] + get_neighbors(g, Q[k]):
            if u in used or any(part[j] == Q[k] and Q[j] == u for j in range(k)):
                continue
            stack.append((part + (u,), used | {u}))
    return out


def bfs_dist(g, Q, G):
    """Fewest joint steps from Q to G (all agents on G at once), None if unreachable."""
    seen, q = {Q: 0}, deque([Q])
    while q:
        c = q.popleft()
        if c == G:
            return seen[c]
        for m in joint_moves(g, c):
            if m not in seen:
                seen[m] = seen[c] + 1
                q.append(m)
    return None


def legal_step(g, A, B):
    if len(set(B)) < len(B):
        return False
    for i in range(len(A)):
        if B[i] != A[i] and B[i] not in get_neighbors(g, A[i]):
            return False
        for j in range(i + 1, len(A)):
            if B[i] == A[j] and B[j] == A[i] and A[i] != A[j]:
                return False
    return True


class Checked(LaCAMMovingTargets):
    """Checks every plan of the inner loop against the BFS oracle."""

    def backtrack(self, N):
        path = super().backtrack(N)
        A = self.A
        assert all(path[0].config[i] == self.phys_config[i] for i in A), "plan does not start at the agents"
        done = set()  # agents captured earlier on the plan have vanished
        for a, b in zip(path, path[1:]):
            on = [i for i in A if i not in done]
            assert legal_step(self.grid, [a.config[i] for i in on], [b.config[i] for i in on]), "illegal plan"
            done |= {i for i in on if b.config[i] == self.G[i]}
        assert done == set(A), "plan does not capture every target"
        return path


# -------------------------------------------------------------- edge cases
def test_static_targets():
    """One trajectory entry = static targets = plain (executed) LaCAM."""
    g = grid_from(["....", ".@@.", "...."])
    res = solve(g, [(0, 0), (2, 3)], [((2, 0), (0, 3))])
    assert res.status == "SOLVED"


def test_all_agents_start_on_targets():
    g = grid_from(["..."])
    res = solve(g, [(0, 0), (0, 2)], [((0, 0), (0, 2))])
    assert res.status == "SOLVED" and res.makespan == 0 and res.capture_time == [0, 0]


def test_one_agent_starts_on_target():
    g = grid_from(["..."])
    res = solve(g, [(0, 0), (0, 2)], [((0, 0), (0, 1))])
    assert res.status == "SOLVED" and res.capture_time == [0, 1]


def test_corridor_chase():
    """Target walks away 2 -> 5 and stops; captured at t=5."""
    g = grid_from(["......"])
    res = solve(g, [(0, 0)], [((0, 2),), ((0, 3),), ((0, 4),), ((0, 5),)])
    assert res.status == "SOLVED" and res.capture_time == [5]


def test_target_walks_into_pursuer():
    g = grid_from(["...."])
    res = solve(g, [(0, 0)], [((0, 3),), ((0, 2),), ((0, 1),), ((0, 0),)])
    assert res.status == "SOLVED" and res.capture_time[0] <= 2


def test_captured_agent_vanishes_and_frees_its_cell():
    g = grid_from(["......"])
    traj = [((0, 3), (0, 2)), ((0, 3), (0, 3)), ((0, 3), (0, 4)), ((0, 3), (0, 5))]
    res = solve(g, [(0, 2), (0, 0)], traj)
    assert res.status == "SOLVED" and res.capture_time == [1, 5]
    assert res.agent_traj[3][1] == (0, 3)  # agent 1 passes where agent 0 was


def test_agents_must_swap_in_a_corridor():
    """Two agents must exchange sides of a 1-wide corridor: impossible."""
    g = grid_from(["...."])
    res = solve(g, [(0, 0), (0, 3)], [((0, 3), (0, 0))])
    assert res.status == "NO_SOLUTION"


def test_swap_with_a_side_pocket():
    """Same swap, but a pocket lets one agent step aside: solvable."""
    g = grid_from(["....", "@.@@"])
    res = solve(g, [(0, 0), (0, 3)], [((0, 3), (0, 0))])
    assert res.status == "SOLVED"


def test_target_in_unreachable_region():
    g = grid_from(["..@.."])
    res = solve(g, [(0, 0)], [((0, 4),)])
    assert res.status == "NO_SOLUTION"


def test_moving_target_behind_a_wall():
    """Target walks along a row that the agent can never reach."""
    g = grid_from(["...", "@@@", "..."])
    res = solve(g, [(0, 0)], [((2, 0),), ((2, 1),), ((2, 2),)])
    assert res.status == "NO_SOLUTION"


def test_full_board():
    """3x3 board with 8 agents (one free cell): permuted static targets."""
    g = np.ones((3, 3), dtype=bool)
    cells = [(y, x) for y in range(3) for x in range(3)]
    starts = cells[:8]
    goals = tuple(cells[1:9])  # every agent shifts by one cell
    res = solve(g, starts, [goals], max_steps=500, max_expansions_per_step=10**6)
    assert res.status == "SOLVED"


def test_targets_keep_moving_until_trajectory_ends():
    """Long random-walk trajectory on a small open map."""
    g = np.ones((6, 6), dtype=bool)
    random.seed(1)
    cur, traj = [(5, 5), (0, 5), (5, 0)], []
    traj.append(tuple(cur))
    for _ in range(100):
        cur = pibt_random_step(g, cur)
        traj.append(tuple(cur))
    assert check_collisions(traj)[0]
    res = solve(g, [(0, 0), (2, 2), (3, 3)], traj, max_steps=300)
    assert res.status == "SOLVED"


def test_scratch_never_collides():
    g = np.ones((5, 5), dtype=bool)
    random.seed(2)
    cur, traj = [(4, 4), (0, 4)], [((4, 4), (0, 4))]
    for _ in range(60):
        cur = pibt_random_step(g, cur)
        traj.append(tuple(cur))
    solve(g, [(0, 0), (4, 0)], traj, reuse_search=False,
          max_expansions_per_step=20_000)


def test_validator_detects_collision():
    g = grid_from(["...", "..."])
    res = solve(g, [(0, 0), (1, 2)], [((0, 2), (1, 0))])
    bad_traj = list(res.agent_traj)
    bad_traj[1] = (bad_traj[0][1], bad_traj[0][1])  # both agents on one cell
    res.agent_traj = bad_traj
    with pytest.raises(AssertionError):
        validate_mt_result(g, [(0, 0), (1, 2)], res)


# ------------------------------------------- random small maps + oracle
def random_case(k):
    r = random.Random(k)
    H, W = r.choice([(3, 3), (3, 4), (4, 4), (5, 5)])
    n = r.choice([1, 2, 3]) if H * W <= 12 else r.choice([1, 2])
    p = r.choice([0.0, 0.1, 0.2, 0.3])
    g = np.array([[r.random() >= p for _ in range(W)] for _ in range(H)])
    free = [tuple(c) for c in np.argwhere(g)]
    if len(free) < 2 * n:
        return None
    starts, targets = r.sample(free, n), r.sample(free, n)
    traj = [tuple(targets)]
    if r.random() < 2 / 3:  # moving targets (else static)
        random.seed(k)
        cur = list(targets)
        for _ in range(40):
            cur = pibt_random_step(g, cur)
            traj.append(tuple(cur))
    return g, starts, traj


@pytest.mark.parametrize("block", range(10))
def test_random_small_maps_with_oracle(block):
    """100 random instances per block (1000 in total)."""
    for k in range(block * 100, block * 100 + 100):
        case = random_case(k)
        if case is None:
            continue
        g, starts, traj = case
        sol = Checked(g, starts, traj, seed=k, max_expansions_per_step=10**6)
        res = sol.run(max_steps=200)
        validate_mt_result(g, starts, res)
        assert res.status in ("SOLVED", "NO_SOLUTION"), (k, res.status)
        if res.status == "NO_SOLUTION":  # must be real
            A = sol.A
            Q = tuple(sol.phys_config[i] for i in A)
            G = tuple(sol.G[i] for i in A)
            assert bfs_dist(g, Q, G) is None, f"instance {k}: NO_SOLUTION but BFS finds a plan"
