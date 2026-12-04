"""Show a board from the tests, step by step in the terminal (and optionally as a GIF).

    python moving_targets/show_case.py --random 17            # random small map #17 of test_small
    python moving_targets/show_case.py --edge swap_pocket     # one of the edge cases below
    python moving_targets/show_case.py --random 17 --gif case17.gif

Legend:  @ obstacle   . free   A,B,C.. agents   a,b,c.. their targets   * agent on its target
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lacam_mt import LaCAMMovingTargets, is_valid_mt_result  # noqa: E402
from test_small import grid_from, random_case  # noqa: E402

EDGE = {  # name: (grid rows, starts, trajectory)
    "corridor_chase": (["......"], [(0, 0)], [((0, 2),), ((0, 3),), ((0, 4),), ((0, 5),)]),
    "vanish": (["......"], [(0, 2), (0, 0)],
               [((0, 3), (0, 2)), ((0, 3), (0, 3)), ((0, 3), (0, 4)), ((0, 3), (0, 5))]),
    "swap_corridor": (["...."], [(0, 0), (0, 3)], [((0, 3), (0, 0))]),
    "swap_pocket": (["....", "@.@@"], [(0, 0), (0, 3)], [((0, 3), (0, 0))]),
    "unreachable": (["..@.."], [(0, 0)], [((0, 4),)]),
    "behind_wall": (["...", "@@@", "..."], [(0, 0)], [((2, 0),), ((2, 1),), ((2, 2),)]),
    "full_board": (["...", "...", "..."],
                   [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1)],
                   [((0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))]),
}


def draw(grid, res, t):
    """One board as text at time t."""
    H, W = grid.shape
    rows = [["." if grid[y, x] else "@" for x in range(W)] for y in range(H)]
    on = [i for i in range(len(res.agent_traj[0])) if res.active[max(t - 1, 0)][i]]
    for i in on:  # targets first, agents drawn over them
        y, x = res.target_traj[t][i]
        rows[y][x] = chr(ord("a") + i % 26)
    for i in on:
        y, x = res.agent_traj[t][i]
        rows[y][x] = "*" if res.target_traj[t][i] == (y, x) else chr(ord("A") + i % 26)
    board = "\n".join(" ".join(r) for r in rows)
    pos = "   ".join(f"{chr(ord('A') + i % 26)}{res.agent_traj[t][i]} -> "
                     f"{chr(ord('a') + i % 26)}{res.target_traj[t][i]}" for i in on)
    return f"{board}\n{pos}"  # positions are (row, col); a target under its agent is hidden


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--random", type=int, help="index of a random small map (0..999)")
    g.add_argument("--edge", choices=sorted(EDGE))
    p.add_argument("--gif", default=None)
    p.add_argument("--max-steps", type=int, default=200)
    a = p.parse_args()

    if a.edge:
        rows, starts, traj = EDGE[a.edge]
        grid, seed = grid_from(rows), 0
    else:
        case = random_case(a.random)
        if case is None:
            sys.exit("this index is skipped in the tests (too few free cells)")
        grid, starts, traj = case
        seed = a.random

    res = LaCAMMovingTargets(grid, starts, traj, seed=seed,
                             max_expansions_per_step=10**6).run(max_steps=a.max_steps)
    print(f"{grid.shape[0]}x{grid.shape[1]} map, {len(starts)} agents, "
          f"{'moving' if len(traj) > 1 else 'static'} targets\n")
    for t in range(len(res.agent_traj)):
        print(f"t={t}   agents left: {sum(res.active[t])}")
        print(draw(grid, res, t), "\n")
    print(f"status: {res.status}   capture times: {res.capture_time}   "
          f"valid: {is_valid_mt_result(grid, starts, res)}")
    if a.gif:
        from run_mt import save_gif
        save_gif(grid, res, a.gif, fps=2)
        print(f"gif: {a.gif}")


if __name__ == "__main__":
    main()
