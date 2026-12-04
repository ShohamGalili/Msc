"""Stage 3: run on every MovingAI map in assets/ with several agent counts.

For each .map file, the first matching .scen file found anywhere under assets/
is used (e.g. assets/<folder>/<map-name>-random-1.scen).

    python moving_targets/benchmark_maps.py                       # all maps, N = 10 20 40
    python moving_targets/benchmark_maps.py -N 10 50 100 --seeds 5
    python moving_targets/benchmark_maps.py --maps maze-32-32-2 room-64-64-8
"""

import argparse
import contextlib
import csv
import io
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lacam_mt import LaCAMMovingTargets, is_valid_mt_result  # noqa: E402
from run_mt import make_instance  # noqa: E402


def find_scen(assets: Path, map_name: str):
    scens = sorted(assets.rglob(f"{map_name}*.scen"))
    return scens[0] if scens else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default=HERE.parent / "assets", type=Path)
    p.add_argument("--maps", nargs="*", default=None, help="map names (default: all)")
    p.add_argument("-N", nargs="+", type=int, default=[10, 20, 40])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--max-expansions", type=int, default=100_000)
    p.add_argument("--step-ms", type=float, default=50.0,
                   help="LaCAM* time budget per step after the first plan (ms)")
    p.add_argument("--refine-iters", type=int, default=None,
                   help="budget in iterations instead of time (deterministic; sets --step-ms off)")
    p.add_argument("--scratch", action="store_true", help="re-plan from scratch every step (baseline)")
    p.add_argument("--csv", default=str(HERE.parent / "results" / "benchmark_maps.csv"),
                   help="output file (default: results/ in the repo root)")
    a = p.parse_args()

    maps = sorted(a.assets.glob("*.map"))
    if a.maps:
        maps = [m for m in maps if m.stem in a.maps]
    rows = []
    print(f"{'map':24s} {'N':>4s} {'seed':>4s} {'status':12s} {'captured':>9s} "
          f"{'makespan':>8s} {'ms/step':>8s} valid")
    for m in maps:
        scen = find_scen(a.assets, m.stem)
        if scen is None:
            print(f"{m.stem:24s} -- no .scen found, skipped")
            continue
        for n in a.N:
            for seed in range(a.seeds):
                try:
                    with contextlib.redirect_stdout(io.StringIO()):  # silence the generator
                        grid, starts, traj = make_instance(m, scen, n, a.max_steps, seed)
                except Exception as e:  # e.g. scenario has fewer than N agents
                    print(f"{m.stem:24s} {n:4d} {seed:4d} skipped: {e}")
                    continue
                t0 = time.perf_counter()
                res = LaCAMMovingTargets(
                    grid, starts, traj, seed=seed,
                    step_time_ms=None if a.refine_iters is not None else a.step_ms,
                    step_refine_iters=a.refine_iters,
                    reuse_search=not a.scratch,
                    max_expansions_per_step=a.max_expansions,
                ).run(max_steps=a.max_steps)
                ms = 1000 * (time.perf_counter() - t0) / max(1, res.makespan)
                valid = is_valid_mt_result(grid, starts, res)
                print(f"{m.stem:24s} {n:4d} {seed:4d} {res.status:12s} "
                      f"{res.num_captured:4d}/{n:<4d} {res.makespan:8d} {ms:8.1f} {valid}")
                rows.append(dict(map=m.stem, scen=scen.name, N=n, seed=seed, status=res.status,
                                 captured=res.num_captured, makespan=res.makespan,
                                 sum_of_capture_times=res.sum_of_costs,
                                 inner_loop_iterations=sum(res.expansions),
                                 ms_per_step=round(ms, 2), valid=valid,
                                 version="scratch" if a.scratch else "lacam_star_incremental"))
    if rows:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"\n{len(rows)} runs saved to {a.csv}")


if __name__ == "__main__":
    main()
