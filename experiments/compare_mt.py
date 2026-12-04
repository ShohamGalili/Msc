"""Compare Incremental LaCAM (lacam_mt.py) with the two naive baselines
(naive_moving_target.py): Repair (naive1_repair_chase) and Replan (naive2_replan).

Every algorithm gets exactly the same instance (map, agents, target trajectory)
and every run is scored by ONE evaluator (`evaluate` below), so SOC and time mean
the same thing for all of them:

  time k     = after k agent moves (agent_traj[0] = starts).
  capture    = agent i at time k stands where its target was at k-1 (agent
               stepped onto it) or where it is at k (target stepped onto the
               agent) - the same rule as lacam_mt.py.
  SOC        = sum of capture times (an agent never captured counts as the
               horizon, and the run is marked unsolved).
  time_ms    = planning time until the last capture (Replan: sum of the
               per-step planner calls up to that step; Repair: whole run;
               Incremental: whole run, it stops by itself when done).
  valid      = no illegal move and no vertex/swap collision among agents
               that have not yet captured their target.

Output: two Excel files (--xlsx, --summary-xlsx; needs openpyxl) and plots,
in --results-dir (default: results/ in the repo root).

No plan: Replan and Incremental both wait in place for a step when no plan
exists for the current target positions (column `waits`).

Summary: SOC / makespan / time are averaged over solved & valid runs only
(an unsolved run would otherwise get a small SOC for stopping early).
`soc_common` / `makespan_common` average only the seeds that EVERY algorithm
solved, so all algorithms are compared on the same runs; plots use them.
`soc_vs_incremental` / `makespan_vs_incremental`: mean ratio alg / incremental
on the seeds both solved (< 1 = the algorithm is better than incremental).

In all three algorithms a captured agent vanishes together with its target
(it no longer moves or blocks). The evaluator also checks that each
algorithm's own capture times agree with this rule.

Algorithms (names in the CSV / plots):
  incremental         LaCAMMovingTargets (LaCAM*, lacam3, anytime): in every step it keeps
                      improving the plan for --inc-ms ms after the first plan
                      (default 50; 0 = first plan only); it minimises SOC or makespan
                      (--inc-objective, default soc)
  repair              naive1: plan once (LaCAM), then follow the target's breadcrumbs
  replan              naive2: new LaCAM every step, first solution (flg_star=False)
  replan*@<B>ms       (optional, off by default) the same naive2_replan, but with LaCAM*
                      (flg_star=True, anytime), budget B ms per step; enable with --replan-star-ms B

Examples (from the repo root):
    uv run python experiments/compare_mt.py                        # all maps, N = 10 20 30
    uv run python experiments/compare_mt.py --maps maze-32-32-2 empty-32-32 -N 10 20 --seeds 3
    uv run python experiments/compare_mt.py --replan-star-ms 50 200 --no-replan-first
    uv run python experiments/compare_mt.py --assets assets/small --maps all -N 2 3 --seeds 1

"""

from __future__ import annotations

import argparse
import contextlib
from openpyxl import Workbook
from openpyxl.styles import Font
import io
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]  # repo root (this file lives in experiments/)
sys.path.insert(0, str(ROOT / "moving_targets"))  # lacam_mt, run_mt
sys.path.insert(0, str(ROOT / "naive"))  # naive_moving_target

from pycam.mapf_utils import Config, get_neighbors  # noqa: E402

from lacam_mt import LaCAMMovingTargets  # noqa: E402
from run_mt import make_instance  # noqa: E402
from naive_moving_target import naive1_repair_chase, naive2_replan  # noqa: E402

DEFAULT_MAPS = [
    "empty-32-32",
    "random-32-32-10",
    "maze-32-32-2",
    "room-64-64-8",
    "warehouse-10-20-10-2-1",
]


# --------------------------------------------------------------------------
# instances
# --------------------------------------------------------------------------
def find_scen(assets: Path, map_name: str, scen_id: int):
    """assets/<map>.map-scen-random/<map>-random-<id>.scen (or any match)."""
    exact = sorted(assets.rglob(f"{map_name}-random-{scen_id}.scen"))
    if exact:
        return exact[0]
    scens = sorted(assets.rglob(f"{map_name}*.scen"))
    return scens[0] if scens else None


# --------------------------------------------------------------------------
# one evaluator for all algorithms
# --------------------------------------------------------------------------
def evaluate(grid, starts, agent_traj, traj) -> dict:
    n = len(starts)
    L = len(traj)

    def tgt(k):
        return traj[min(k, L - 1)]

    cap = [None] * n
    for i in range(n):
        if tuple(agent_traj[0][i]) == tuple(traj[0][i]):
            cap[i] = 0
    valid, reason = tuple(map(tuple, agent_traj[0])) == tuple(map(tuple, starts)), ""
    if not valid:
        reason = "wrong start"
    horizon = len(agent_traj) - 1
    last = 0
    for k in range(1, len(agent_traj)):
        if all(c is not None for c in cap):
            break
        P, A = agent_traj[k - 1], agent_traj[k]
        on = [i for i in range(n) if cap[i] is None]
        if valid:
            seen = {}
            for i in on:
                u, v = tuple(P[i]), tuple(A[i])
                if v != u and v not in get_neighbors(grid, u):
                    valid, reason = False, f"agent {i} jumps at t={k}"
                    break
                if v in seen:
                    valid, reason = False, f"vertex collision {seen[v]},{i} at t={k}"
                    break
                seen[v] = i
            if valid:
                pos_prev = {tuple(P[i]): i for i in on}
                for i in on:
                    j = pos_prev.get(tuple(A[i]))
                    if j is not None and j != i and tuple(A[j]) == tuple(P[i]):
                        valid, reason = False, f"swap collision {i},{j} at t={k}"
                        break
        for i in on:
            a = tuple(A[i])
            if a == tuple(tgt(k - 1)[i]) or a == tuple(tgt(k)[i]):
                cap[i] = k
        last = k
    solved = all(c is not None for c in cap)
    makespan = max(c for c in cap) if solved else horizon
    soc = sum(horizon if c is None else c for c in cap)
    return dict(capture_time=cap, solved=solved, captured=sum(c is not None for c in cap),
                makespan=makespan, soc=soc, valid=valid, invalid_reason=reason,
                steps_checked=last)


# --------------------------------------------------------------------------
# algorithm wrappers -> (agent_traj, time_ms, extra)
# --------------------------------------------------------------------------
def run_incremental(grid, starts, traj, max_steps, seed, max_expansions, step_ms, objective="soc"):
    # build the solver first (input check etc.), then time only the run itself -
    # the same as Replan, whose setup is not part of its per-step planner times
    solver = LaCAMMovingTargets(grid, starts, traj, seed=seed,
                                max_expansions_per_step=max_expansions,
                                step_time_ms=step_ms,  # LaCAM* improvement time per step
                                objective=objective)  # what LaCAM* minimises: soc / makespan
    t0 = time.perf_counter()
    res = solver.run(max_steps=max_steps)
    ms = 1000 * (time.perf_counter() - t0)
    return res.agent_traj, ms, dict(status=res.status, capture_time=res.capture_time,
                                    waits=len(res.waits))


def run_repair(grid, starts, traj, max_steps, seed, time_limit_ms, star):
    path = traj[: max_steps + 1]  # naive1 makes len(path)-1 moves
    r = naive1_repair_chase(grid, Config(list(starts)), path, time_limit_ms=time_limit_ms,
                            total_limit_ms=10**9, seed=seed, flg_star=star, verbose=0)
    status = "PLAN_FAILED" if r.failed_steps else "DONE"
    return list(r.solution), r.total_time_ms, dict(status=status, capture_time=r.capture_time)


def run_replan(grid, starts, traj, max_steps, seed, time_limit_ms, star):
    path = traj[:max_steps]  # naive2 makes len(path) moves; stops once all are captured
    r = naive2_replan(grid, Config(list(starts)), path, time_limit_ms=time_limit_ms,
                      total_limit_ms=10**9, seed=seed, flg_star=star, verbose=0)
    return list(r.solution), r.segment_times_ms, dict(status="DONE", waits=len(r.failed_steps),
                                                       capture_time=r.capture_time)


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------
# reference categorical palette (fixed order: one color per algorithm)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def make_plots(summary, algs, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    color = {a: PALETTE[k % len(PALETTE)] for k, a in enumerate(algs)}
    marker = {a: MARKERS[k % len(MARKERS)] for k, a in enumerate(algs)}
    out_dir.mkdir(parents=True, exist_ok=True)
    maps = sorted({m for m, _, _ in summary})
    files = []

    # 1) per map: SOC vs N and time vs N (two separate axes, never a dual axis)
    for m in maps:
        fig, (ax1, ax3, ax2) = plt.subplots(1, 3, figsize=(17, 4.5))
        for a in algs:
            Ns = sorted(n for mm, n, aa in summary if mm == m and aa == a)
            if not Ns:
                continue
            rows = [summary[(m, n, a)] for n in Ns]
            ax1.plot(Ns, [r["soc_common"] if r["soc_common"] is not None else r["soc_mean"]
                          for r in rows], color=color[a], marker=marker[a],
                     lw=2, ms=8, label=a)
            ax3.plot(Ns, [r["makespan_common"] if r["makespan_common"] is not None
                          else r["makespan_mean"] for r in rows], color=color[a], marker=marker[a],
                     lw=2, ms=8, label=a)
            ax2.plot(Ns, [r["time_mean"] for r in rows], color=color[a], marker=marker[a],
                     lw=2, ms=8, label=a)
        ax1.set_title(f"{m}: SOC on runs all solved (lower is better)", loc="left")
        ax1.set_xlabel("number of agents"), ax1.set_ylabel("SOC (sum of capture times)")
        ax3.set_title(f"{m}: makespan on runs all solved (lower is better)", loc="left")
        ax3.set_xlabel("number of agents"), ax3.set_ylabel("makespan (last capture time)")
        ax2.set_title(f"{m}: planning time (lower is better)", loc="left")
        ax2.set_xlabel("number of agents"), ax2.set_ylabel("time [ms], log scale")
        ax2.set_yscale("log")
        ax1.legend(frameon=False)
        fig.tight_layout()
        f = out_dir / f"compare_{m}.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f)

    # 2) quality vs time: every (map, N) cell, SOC normalised by incremental
    if "incremental" in algs:
        fig, ax = plt.subplots(figsize=(7, 5))
        for a in algs:
            xs, ys = [], []
            for (m, n, aa), r in summary.items():
                base = summary.get((m, n, "incremental"))
                if aa != a or base is None or not base["soc_common"] or r["soc_common"] is None:
                    continue
                xs.append(r["time_mean"])
                ys.append(r["soc_common"] / base["soc_common"])
            if xs:
                ax.scatter(xs, ys, s=60, color=color[a], marker=marker[a], label=a,
                           edgecolors="#fcfcfb", linewidths=2)
        ax.axhline(1.0, color="#8a8984", lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("planning time [ms], log scale")
        ax.set_ylabel("SOC / SOC(incremental)")
        ax.set_title("Quality vs time (each point = one map × N, mean over seeds)", loc="left")
        ax.legend(frameon=False)
        fig.tight_layout()
        f = out_dir / "compare_quality_vs_time.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f)
    return files


# --------------------------------------------------------------------------
# Excel output
# --------------------------------------------------------------------------
def to_xlsx_name(path) -> str:
    """Force the .xlsx extension (e.g. results.csv -> results.xlsx)."""
    p = Path(path)
    return str(p.with_suffix(".xlsx"))


def write_xlsx(path, fields, rows, sheet):
    """One sheet: bold header, frozen first row, filters, column widths."""
    wb = Workbook()
    ws = wb.active
    ws.title = sheet
    ws.append(fields)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append([None if r.get(k) in ("", None) else r.get(k) for k in fields])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for k, col in enumerate(ws.columns):
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 40)
    wb.save(path)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assets", default=ROOT / "assets", type=Path)
    p.add_argument("--maps", nargs="*", default=DEFAULT_MAPS, help="map names ('all' = every .map)")
    p.add_argument("-N", nargs="+", type=int, default=[10, 20, 30])
    p.add_argument("--seeds", type=int, default=3, help="seeds 0..S-1 (target motion + solver)")
    p.add_argument("--scen-id", type=int, default=1, help="which <map>-random-<id>.scen")
    p.add_argument("--max-steps", type=int, default=1000, help="horizon (agent moves), same for all algorithms")
    p.add_argument("--max-expansions", type=int, default=100_000, help="incremental: per-step limit")
    p.add_argument("--inc-ms", type=float, default=50.0,
                   help="incremental: time [ms] LaCAM* keeps improving the plan in every step "
                        "after the first plan is found (0 = first plan only)")
    p.add_argument("--inc-objective", choices=["soc", "makespan"], default="soc",
                   help="incremental: cost LaCAM* minimises (default soc)")
    p.add_argument("--repair-ms", type=int, default=5000, help="repair: limit of the single plan")
    p.add_argument("--repair-star", action="store_true", help="repair: LaCAM* (anytime) for the plan")
    p.add_argument("--replan-first-ms", type=int, default=5000,
                   help="replan (first solution): per-step limit")
    p.add_argument("--no-replan-first", action="store_true", help="skip replan with flg_star=False")
    p.add_argument("--replan-star-ms", nargs="*", type=int, default=[],
                   help="optional: replan* = naive2_replan with LaCAM* (flg_star=True), budget per "
                        "step in ms (off by default; several values = several runs)")
    p.add_argument("--xlsx", "--csv", dest="csv", default="compare_mt_results.xlsx",
                   help="per-run results (Excel)")
    p.add_argument("--summary-xlsx", "--summary-csv", dest="summary_csv",
                   default="compare_mt_summary.xlsx", help="summary (Excel)")
    p.add_argument("--plots", default="compare_plots", help="plot directory ('' = no plots)")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results",
                   help="folder for all outputs (results, summary, plots); created if missing "
                        "(default: results/ in the repo root)")
    a = p.parse_args()

    if a.maps == ["all"]:
        a.maps = sorted(m.stem for m in a.assets.glob("*.map"))

    algs = ["incremental", "repair"]
    if not a.no_replan_first:
        algs.append("replan")
    algs += [f"replan*@{b}ms" for b in a.replan_star_ms]

    rows = []
    hdr = f"{'map':24s} {'N':>4s} {'seed':>4s} {'algorithm':16s} {'captured':>9s} {'SOC':>7s} {'makespan':>8s} {'time[ms]':>10s} valid"
    print(hdr)
    print("-" * len(hdr))
    for m in a.maps:
        map_file = a.assets / f"{m}.map"
        scen = find_scen(a.assets, m, a.scen_id)
        if not map_file.exists() or scen is None:
            print(f"{m:24s} -- map or .scen not found, skipped")
            continue
        for n in a.N:
            for seed in range(a.seeds):
                try:
                    with contextlib.redirect_stdout(io.StringIO()):  # silence the generator
                        grid, starts, traj = make_instance(map_file, scen, n, a.max_steps, seed)
                except Exception as e:
                    print(f"{m:24s} {n:4d} {seed:4d} skipped: {e}")
                    continue
                if len(starts) < n:
                    print(f"{m:24s} {n:4d} {seed:4d} skipped: scenario has only {len(starts)} agents")
                    continue
                for alg in algs:
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            if alg == "incremental":
                                at, t_ms, extra = run_incremental(grid, starts, traj, a.max_steps,
                                                                  seed, a.max_expansions,
                                                                  a.inc_ms, a.inc_objective)
                            elif alg == "repair":
                                at, t_ms, extra = run_repair(grid, starts, traj, a.max_steps, seed,
                                                             a.repair_ms, a.repair_star)
                            elif alg == "replan":
                                at, t_ms, extra = run_replan(grid, starts, traj, a.max_steps, seed,
                                                             a.replan_first_ms, False)
                            else:
                                budget = int(alg.split("@")[1][:-2])
                                at, t_ms, extra = run_replan(grid, starts, traj, a.max_steps, seed,
                                                             budget, True)
                    except Exception as e:  # keep the benchmark going
                        print(f"{m:24s} {n:4d} {seed:4d} {alg:16s} CRASH: {e!r}")
                        rows.append(dict(map=m, N=n, seed=seed, algorithm=alg,
                                         inc_ms=a.inc_ms if alg == "incremental" else "",
                               inc_objective=a.inc_objective if alg == "incremental" else "",
                                         status="CRASH",
                                         solved=False, captured=0, soc=None, makespan=None,
                                         time_ms=None, total_time_ms=None, valid=False,
                                         invalid_reason=repr(e), waits=None))
                        continue
                    ev = evaluate(grid, starts, at, traj)
                    own = extra.get("capture_time")
                    if own is not None and list(own) != ev["capture_time"]:
                        ev["valid"] = False
                        ev["invalid_reason"] = (f"own capture times {own} differ from the "
                                                f"evaluator's {ev['capture_time']}")
                    if isinstance(t_ms, list):  # replan: per-step times -> time until done
                        total = sum(t_ms)
                        t_ms = sum(t_ms[: ev["makespan"]])
                    else:
                        total = t_ms
                    row = dict(map=m, N=n, seed=seed, algorithm=alg,
                               inc_ms=a.inc_ms if alg == "incremental" else "",
                               inc_objective=a.inc_objective if alg == "incremental" else "",
                               status=extra.get("status", ""), solved=ev["solved"],
                               captured=ev["captured"], soc=ev["soc"], makespan=ev["makespan"],
                               time_ms=round(t_ms, 2), total_time_ms=round(total, 2),
                               valid=ev["valid"], invalid_reason=ev["invalid_reason"],
                               waits=extra.get("waits", 0))
                    rows.append(row)
                    print(f"{m:24s} {n:4d} {seed:4d} {alg:16s} {ev['captured']:4d}/{n:<4d} "
                          f"{ev['soc']:7d} {ev['makespan']:8d} {t_ms:10.1f} {ev['valid']}"
                          + (f"  ({ev['invalid_reason']})" if not ev["valid"] else ""))

    if not rows:
        print("no runs")
        return
    a.csv, a.summary_csv = to_xlsx_name(a.csv), to_xlsx_name(a.summary_csv)
    if a.results_dir is not None:  # put every output file into this folder
        a.results_dir.mkdir(parents=True, exist_ok=True)
        a.csv = str(a.results_dir / Path(a.csv).name)
        a.summary_csv = str(a.results_dir / Path(a.summary_csv).name)
        if a.plots:
            a.plots = str(a.results_dir / Path(a.plots).name)
    write_xlsx(a.csv, list(rows[0].keys()), rows, "results")

    # ---- summary: mean over seeds per (map, N, algorithm)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["map"], r["N"], r["algorithm"])].append(r)
    def good(r):  # solved and valid
        return bool(r["solved"]) and bool(r["valid"])

    by_run = {(r["map"], r["N"], r["seed"], r["algorithm"]): r for r in rows}
    # seeds of (map, N) that every algorithm solved validly
    common = defaultdict(set)
    for (m, n, alg) in groups:
        for seed in range(a.seeds):
            if all(by_run.get((m, n, seed, x)) and good(by_run[(m, n, seed, x)]) for x in algs):
                common[(m, n)].add(seed)

    summary = {}
    for key, rs in groups.items():
        ok = [r for r in rs if good(r)]
        com = [r for r in ok if r["seed"] in common[key[:2]]]
        summary[key] = dict(
            runs=len(rs),
            success_rate=len(ok) / len(rs),
            valid_rate=sum(bool(r["valid"]) for r in rs) / len(rs),
            soc_mean=mean(r["soc"] for r in ok) if ok else None,
            soc_common=mean(r["soc"] for r in com) if com else None,
            common_runs=len(com),
            makespan_mean=mean(r["makespan"] for r in ok) if ok else None,
            makespan_common=mean(r["makespan"] for r in com) if com else None,
            time_mean=mean(r["time_ms"] for r in ok) if ok else None,
            waits_mean=mean(r["waits"] for r in rs if r["waits"] is not None) if rs else None,
        )
    # SOC / makespan ratio vs incremental on the SAME seeds where both solved validly
    for (m, n, alg), s in summary.items():
        for metric in ("soc", "makespan"):
            ratios = []
            for seed in range(a.seeds):
                x, b = by_run.get((m, n, seed, alg)), by_run.get((m, n, seed, "incremental"))
                if x and b and good(x) and good(b) and b[metric]:
                    ratios.append(x[metric] / b[metric])
            s[f"{metric}_vs_incremental"] = mean(ratios) if ratios else None

    fields = ["map", "N", "algorithm", "inc_ms", "inc_objective", "runs", "success_rate", "valid_rate", "soc_mean",
              "soc_common", "common_runs", "soc_vs_incremental", "makespan_mean",
              "makespan_common", "makespan_vs_incremental", "time_mean", "waits_mean"]
    summary_rows = []
    for (m, n, alg) in sorted(summary, key=lambda k: (k[0], k[1], algs.index(k[2]))):
        s = summary[(m, n, alg)]
        summary_rows.append({"map": m, "N": n, "algorithm": alg,
                             "inc_ms": a.inc_ms if alg == "incremental" else "",
                             "inc_objective": a.inc_objective if alg == "incremental" else "",
                             **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}})
    write_xlsx(a.summary_csv, fields, summary_rows, "summary")

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    print("\n" + "=" * 116)
    print(f"{'SUMMARY (mean over seeds)':^116}")
    print("=" * 116)
    print(f"{'map':24s} {'N':>4s} {'algorithm':16s} {'success':>8s} {'SOC':>9s} {'SOC_com':>8s} "
          f"{'SOC/inc':>8s} {'makespan':>9s} {'mks_com':>8s} {'mks/inc':>8s} {'time[ms]':>10s} {'waits':>6s}")
    for (m, n, alg) in sorted(summary, key=lambda k: (k[0], k[1], algs.index(k[2]))):
        s = summary[(m, n, alg)]
        print(f"{m:24s} {n:4d} {alg:16s} {s['success_rate']:8.0%} {fmt(s['soc_mean'], '9.1f')} "
              f"{fmt(s['soc_common'], '8.1f')} {fmt(s['soc_vs_incremental'], '8.2f')} "
              f"{fmt(s['makespan_mean'], '9.1f')} {fmt(s['makespan_common'], '8.1f')} "
              f"{fmt(s['makespan_vs_incremental'], '8.2f')} {fmt(s['time_mean'], '10.1f')} "
              f"{fmt(s['waits_mean'], '6.1f')}")

    # overall: every algorithm vs incremental on the runs both solved validly
    if "incremental" in algs:
        keys = {(r["map"], r["N"], r["seed"]) for r in rows}
        for metric, label in (("soc", "SOC"), ("makespan", "makespan")):
            print("\n" + f"{'OVERALL vs incremental: ' + label + ' (runs both solved)':^96}")
            print(f"{'algorithm':16s} {'solved':>9s} {'common':>7s} {label + ' alg':>13s} "
                  f"{label + ' inc':>13s} {'alg/inc':>8s} {'inc better':>11s} {'inc worse':>10s} {'tie':>5s}")
            for alg in algs:
                mine = [by_run[k + (alg,)] for k in keys if k + (alg,) in by_run]
                pairs = [(by_run[k + (alg,)], by_run[k + ("incremental",)]) for k in keys
                         if k + (alg,) in by_run and k + ("incremental",) in by_run
                         and good(by_run[k + (alg,)]) and good(by_run[k + ("incremental",)])]
                sa, si = sum(x[metric] for x, _ in pairs), sum(b[metric] for _, b in pairs)
                better = sum(b[metric] < x[metric] for x, b in pairs)
                worse = sum(b[metric] > x[metric] for x, b in pairs)
                print(f"{alg:16s} {sum(map(good, mine)):4d}/{len(mine):<4d} {len(pairs):7d} {sa:13d} "
                      f"{si:13d} {fmt(sa / si if si else None, '8.3f')} {better:11d} {worse:10d} "
                      f"{len(pairs) - better - worse:5d}")
    print(f"\nper-run results : {a.csv}\nsummary         : {a.summary_csv}")
    if a.plots:
        files = make_plots(summary, algs, Path(a.plots))
        print("plots           : " + ", ".join(str(f) for f in files))


if __name__ == "__main__":
    main()