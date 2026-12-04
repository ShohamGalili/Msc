"""Larger maps (no exact optimum available): does the solver solve, are the
paths valid, and does the makespan go down with more improvement budget?

Lower bound for comparison: every agent alone, knowing the whole target
trajectory, needs at least LB_i moves to catch its target (no other agents);
LB = max_i LB_i <= makespan of any solution.

    uv run python moving_targets/large_check.py
"""
from __future__ import annotations

import contextlib
import io
import statistics as st
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lacam_mt import LaCAMMovingTargets, is_valid_mt_result  # noqa: E402
from opt_check import instance  # noqa: E402
from pycam.dist_table import DistTable  # noqa: E402

ROOT = HERE.parent


def lower_bound(grid, starts, traj):
    """max over agents of the earliest capture time when alone (capture rule:
    agent at k on the target's cell of time k-1 or k)."""
    lb = 0
    L = len(traj)
    for i, s in enumerate(starts):
        dt = DistTable(grid, s)  # distances from the start of agent i
        k = 0
        cap = L + grid.size
        while k < cap:
            if k == 0 and traj[0][i] == s:
                break
            cells = [traj[min(k, L - 1)][i]] + ([traj[min(k - 1, L - 1)][i]] if k > 0 else [])
            if any(dt.get(c) <= k for c in cells):
                break
            k += 1
        lb = max(lb, k)
    return lb


def instances():
    out = []
    try:
        from run_mt import make_instance
        mp = ROOT / "assets" / "random-32-32-10.map"
        sc = ROOT / "assets" / "random-32-32-10-random-1.scen"
        for n in (10, 20, 30, 50):
            for seed in range(5):
                with contextlib.redirect_stdout(io.StringIO()):
                    g, s, tr = make_instance(mp, sc, n, 1000, seed)
                out.append((f"random-32-32-10 N={n}", g, s, tr))
    except Exception as e:  # map not available
        print("random-32-32-10 skipped:", e)
    for n in (5, 10, 15):
        for seed in range(5):
            g, s, tr = instance(8, 8, n, 0.0, 300, seed)
            out.append((f"empty 8x8 N={n}", g, s, tr))
    for n in (10, 20):
        for seed in range(5):
            g, s, tr = instance(16, 16, n, 0.15, 500, seed)
            out.append((f"random 16x16 N={n}", g, s, tr))
    return out


BUDGETS = [("0 iterations", dict(step_time_ms=None, step_refine_iters=0)),
           ("20 iterations", dict(step_time_ms=None, step_refine_iters=20)),
           ("100 iterations", dict(step_time_ms=None, step_refine_iters=100)),
           ("500 iterations", dict(step_time_ms=None, step_refine_iters=500)),
           ("25 ms", dict(step_time_ms=25.0))]


def main():
    insts = instances()
    rows = {}
    for name, g, s, tr in insts:
        lb = lower_bound(g, s, tr)
        for lab, kw in BUDGETS:
            t0 = time.perf_counter()
            res = LaCAMMovingTargets(g, s, tr, seed=0, objective="makespan", **kw).run(1000)
            ms = 1000 * (time.perf_counter() - t0)
            ok = res.status == "SOLVED"
            valid = is_valid_mt_result(g, s, res)
            impr = [(f - p) / f for f, p in zip(res.first_cost, res.plan_cost) if f > 0]
            rows.setdefault((name, lab), []).append(dict(ok=ok, valid=valid, mk=res.makespan, lb=lb,
                                                         impr=st.mean(impr) if impr else 0.0, ms=ms))
        print(".", end="", flush=True)
    print()
    print(f"{'instances':22s} {'budget':15s} {'solved':>7s} {'valid':>6s} {'makespan':>9s} "
          f"{'LB':>6s} {'mk/LB':>6s} {'plan impr/step':>15s} {'ms/run':>8s}")
    for (name, lab), v in rows.items():
        ok = [x for x in v if x["ok"]]
        mk = st.mean(x["mk"] for x in ok) if ok else float("nan")
        lb = st.mean(x["lb"] for x in ok) if ok else float("nan")
        print(f"{name:22s} {lab:15s} {len(ok):3d}/{len(v):<3d} {sum(x['valid'] for x in v):3d}/{len(v):<2d} "
              f"{mk:9.1f} {lb:6.1f} {mk / lb:6.2f} {100 * st.mean(x['impr'] for x in v):14.1f}% "
              f"{st.mean(x['ms'] for x in v):8.0f}")


if __name__ == "__main__":
    main()
