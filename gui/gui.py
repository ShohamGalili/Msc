#!/usr/bin/env python3
"""
gui.py — Flask-based interactive visualiser for Moving Target Search algorithms.

Usage (from the repo root):
    python gui/gui.py
    python gui/gui.py --port 5000

Open  http://localhost:5000  in your browser.

Run on terminal: .venv/bin/python gui/gui.py
"""

import argparse
import pickle
import sys
from pathlib import Path

from flask import Flask, jsonify, request, render_template_string

ROOT = Path(__file__).resolve().parent.parent  # repo root (this file lives in gui/)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "naive"))  # for naive_moving_target
sys.path.insert(0, str(ROOT / "moving_targets"))  # for lacam_mt

import time

from pycam import get_grid, get_scenario
from naive_moving_target import MTSResult, naive1_repair_chase, naive2_replan
from lacam_mt import LaCAMMovingTargets

INC_STEP_MS = 50  # incremental: LaCAM* improvement time per step (as compare_mt.py --inc-ms)


def incremental_lacam_mt(grid, starts, traj, *, time_limit_ms=None, total_limit_ms=None,
                         verbose=0) -> MTSResult:
    """Run LaCAMMovingTargets (moving_targets/lacam_mt.py) and wrap its result in the
    MTSResult format the GUI uses for the naive baselines.
    time_limit_ms / total_limit_ms / verbose are accepted for a uniform call and ignored:
    the incremental solver has its own per-step budget (INC_STEP_MS)."""
    n = len(starts)
    solver = LaCAMMovingTargets(grid, list(starts.positions), traj, step_time_ms=INC_STEP_MS)
    t0 = time.perf_counter()
    res = solver.run(max_steps=len(traj))
    total_ms = (time.perf_counter() - t0) * 1000
    steps = max(len(res.agent_traj) - 1, 1)
    return MTSResult(
        algorithm="incremental",
        solution=[tuple(map(tuple, cfg)) for cfg in res.agent_traj],
        segment_solutions=[],
        segment_times_ms=[total_ms / steps] * steps,  # per-step times are not recorded: mean
        total_time_ms=total_ms,
        num_target_steps=steps,
        num_lacam_calls=steps,  # one incremental search step per timestep
        failed_steps=list(res.waits),
        total_agents=n,
        sum_of_costs=res.sum_of_costs,
        agents_achieved=res.num_captured,
        capture_time=list(res.capture_time),
    )

# ---------------------------------------------------------------------------
# Startup – load shared data once
# ---------------------------------------------------------------------------

ASSETS   = ROOT / "assets"
MAP_NAME = "random-32-32-10"

grid = get_grid(ASSETS / f"{MAP_NAME}.map")
with open(ASSETS / f"{MAP_NAME}_trajectory.pkl", "rb") as f:
    _trajectory = pickle.load(f)

ALGO_FNS = {
    "naive1":      naive1_repair_chase,
    "naive2":      naive2_replan,
    "incremental": incremental_lacam_mt,
}

ALGO_LABELS = {
    "naive1":      "1: Repair / Chase",
    "naive2":      "2: Full Re-plan",
    "incremental": "3: Incremental LaCAM★",
}

# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

app = Flask(__name__)


def _result_to_dict(result, traj):
    return {
        "algorithm": result.algorithm,
        "solution":  [[list(pos) for pos in frame] for frame in result.solution],
        "segment_times_ms": [round(t, 2) for t in result.segment_times_ms],
        "stats": {
            "agents_reached":     result.agents_achieved,
            "total_agents":       result.total_agents,
            "sum_of_costs":       result.sum_of_costs,
            "num_lacam_calls":    result.num_lacam_calls,
            "total_time_ms":      round(result.total_time_ms, 1),
            "total_task_timeout": result.total_task_timeout,
        },
    }


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/map")
def api_map():
    H, W = grid.shape
    return jsonify({"width": W, "height": H, "grid": grid.tolist()})


@app.route("/api/run", methods=["POST"])
def api_run():
    body       = request.get_json()
    algo       = body.get("algorithm", "naive2")
    num_agents = int(body.get("agents", 20))
    max_steps  = int(body.get("steps",  80))

    starts, _ = get_scenario(ASSETS / f"{MAP_NAME}.scen", num_agents)
    traj      = [step[:num_agents] for step in _trajectory[:max_steps]]

    result = ALGO_FNS[algo](
        grid, starts, traj,
        time_limit_ms=3000, total_limit_ms=120_000, verbose=0,
    )
    d = _result_to_dict(result, traj)
    d["trajectory"] = [[list(pos) for pos in frame] for frame in traj]
    return jsonify(d)


@app.route("/api/run-all", methods=["POST"])
def api_run_all():
    body       = request.get_json()
    num_agents = int(body.get("agents", 20))
    max_steps  = int(body.get("steps",  80))

    starts, _ = get_scenario(ASSETS / f"{MAP_NAME}.scen", num_agents)
    traj      = [step[:num_agents] for step in _trajectory[:max_steps]]

    results = {}
    for key, fn in ALGO_FNS.items():
        r = fn(grid, starts, traj,
               time_limit_ms=3000, total_limit_ms=120_000, verbose=0)
        results[key] = _result_to_dict(r, traj)

    return jsonify({
        "results":    results,
        "trajectory": [[list(pos) for pos in frame] for frame in traj],
    })


# ---------------------------------------------------------------------------
# HTML / CSS / JS  (single embedded file)
# ---------------------------------------------------------------------------

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>MTS Visualiser</title>
<style>
/* ── Reset & base ──────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg:      #1e1e2e;
  --surface: #181825;
  --panel:   #313244;
  --border:  #45475a;
  --text:    #cdd6f4;
  --muted:   #a6adc8;
  --blue:    #89b4fa;
  --green:   #a6e3a1;
  --orange:  #fab387;
  --red:     #f38ba8;
  --purple:  #cba6f7;
  --algo1:   #89b4fa;
  --algo2:   #fab387;
  --algo3:   #a6e3a1;
  --algo4:   #f38ba8;
}
body {
  background: var(--bg);
  color: var(--text);
  font-family: 'Courier New', monospace;
  font-size: 13px;
  height: 100vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

/* ── Top header ────────────────────────────────────────────── */
#header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 16px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}
#header h1 { font-size: 14px; color: var(--blue); letter-spacing: 1px; }

/* ── Tab buttons ───────────────────────────────────────────── */
.tabs { display: flex; gap: 4px; }
.tab-btn {
  background: var(--panel);
  color: var(--muted);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 5px 14px;
  cursor: pointer;
  font-family: inherit;
  font-size: 12px;
  transition: all 0.15s;
}
.tab-btn.active {
  background: var(--blue);
  color: var(--bg);
  border-color: var(--blue);
  font-weight: bold;
}

/* ── Shared utility classes ────────────────────────────────── */
canvas {
  display: block;
  background: #181825;
  border: 1px solid var(--border);
  border-radius: 4px;
}
button {
  background: var(--panel);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 5px 11px;
  cursor: pointer;
  font-family: inherit;
  font-size: 12px;
  transition: background 0.12s;
}
button:hover:not(:disabled)  { background: var(--border); }
button:active:not(:disabled) { background: #585b70; }
button:disabled { opacity: 0.4; cursor: not-allowed; }

.btn-run {
  background: var(--green);
  color: var(--bg);
  font-weight: bold;
  font-size: 13px;
  border: none;
  padding: 8px 18px;
}
.btn-run:hover:not(:disabled) { background: #b9edb5; }

.btn-play {
  background: var(--blue);
  color: var(--bg);
  font-weight: bold;
  min-width: 90px;
}
.btn-play:hover:not(:disabled) { background: #a0c4ff; }

input[type=range] {
  cursor: pointer;
  vertical-align: middle;
}
.panel-title {
  font-size: 10px;
  color: var(--blue);
  text-transform: uppercase;
  letter-spacing: 1px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 3px;
  margin-bottom: 8px;
}
.slider-row { display: flex; flex-direction: column; gap: 3px; margin-bottom: 8px; }
.slider-hdr { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }

/* ── Loading overlay ───────────────────────────────────────── */
#loading {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(30,30,46,0.88);
  z-index: 200;
  align-items: center;
  justify-content: center;
  flex-direction: column;
  gap: 14px;
  font-size: 15px;
  color: var(--blue);
}
#loading.show { display: flex; }
.spinner {
  width: 44px; height: 44px;
  border: 4px solid var(--panel);
  border-top-color: var(--blue);
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
#load-progress { font-size: 12px; color: var(--muted); }

/* ═══════════════════════════════════════════════════════════
   SINGLE VIEW
═══════════════════════════════════════════════════════════ */
#view-single {
  display: flex;
  flex: 1;
  overflow: hidden;
}
/* Left – canvas */
#single-left {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 10px 12px;
  gap: 7px;
  min-width: 0;
}
#single-canvas-wrap {
  width: 100%;
  max-width: 540px;
  aspect-ratio: 1 / 1;
}
#single-canvas { width: 100%; height: 100%; }
.step-row {
  width: 100%;
  max-width: 540px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.step-row input[type=range] { flex: 1; accent-color: var(--blue); }
.step-lbl { font-size: 11px; color: var(--muted); white-space: nowrap; min-width: 66px; text-align: right; }
.pb-row { display: flex; gap: 7px; }
.status-bar { font-size: 11px; color: var(--muted); text-align: center; max-width: 540px; width: 100%; min-height: 15px; }
/* Right – controls */
#single-right {
  width: 260px;
  flex-shrink: 0;
  background: var(--surface);
  border-left: 1px solid var(--border);
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  overflow-y: auto;
}
.algo-opt {
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 5px 6px;
  border-radius: 4px;
  cursor: pointer;
  font-size: 12px;
}
.algo-opt:hover { background: var(--panel); }
.algo-opt input { accent-color: var(--blue); cursor: pointer; }
#single-stats {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 9px;
  font-size: 11px;
  line-height: 1.85;
  color: var(--muted);
  white-space: pre;
  flex: 1;
}

/* ═══════════════════════════════════════════════════════════
   COMPARE VIEW
═══════════════════════════════════════════════════════════ */
#view-compare {
  display: none;
  flex: 1;
  flex-direction: column;
  overflow: hidden;
}

/* Top control bar */
#compare-top {
  display: flex;
  align-items: center;
  gap: 18px;
  padding: 8px 16px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
  flex-wrap: wrap;
}
#compare-top .slider-row { margin: 0; flex-direction: row; align-items: center; gap: 8px; }
#compare-top .slider-hdr { display: none; }
#compare-top label { font-size: 11px; color: var(--muted); white-space: nowrap; }
#compare-top input[type=range] { width: 120px; accent-color: var(--green); }
.cmp-note { font-size: 10px; color: var(--muted); margin-left: auto; font-style: italic; }

/* Main compare body */
#compare-body {
  display: flex;
  flex: 1;
  overflow: hidden;
  gap: 0;
}

/* Left: 3-column grid */
#compare-left {
  flex: 1;
  display: flex;
  flex-direction: column;
  padding: 10px 10px 6px 10px;
  gap: 6px;
  min-width: 0;
}
#grid-2x2 {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  grid-template-rows: 1fr;
  gap: 6px;
  flex: 1;
  min-height: 0;
}
.algo-cell {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
  min-height: 0;
}
.algo-cell-label {
  font-size: 11px;
  font-weight: bold;
  padding: 2px 5px;
  border-radius: 3px;
  text-align: center;
  flex-shrink: 0;
}
.algo-cell canvas {
  flex: 1;
  width: 100%;
  height: 100%;
}
.cell-naive1      .algo-cell-label { background: var(--algo1); color: var(--bg); }
.cell-naive2      .algo-cell-label { background: var(--algo2); color: var(--bg); }
.cell-incremental .algo-cell-label { background: var(--algo4); color: var(--bg); }

/* Playback row for compare */
#compare-pb {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-shrink: 0;
}
#compare-pb input[type=range] { flex: 1; accent-color: var(--blue); }
#compare-pb .step-lbl { min-width: 64px; font-size: 11px; color: var(--muted); text-align: right; }
.compare-status { font-size: 11px; color: var(--muted); text-align: center; flex-shrink: 0; }

/* Right: stats + charts */
#compare-right {
  width: 300px;
  flex-shrink: 0;
  background: var(--surface);
  border-left: 1px solid var(--border);
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  overflow-y: auto;
}

/* Comparison table */
#cmp-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11px;
}
#cmp-table th {
  color: var(--blue);
  text-align: left;
  padding: 3px 4px;
  border-bottom: 1px solid var(--border);
  font-size: 10px;
  white-space: nowrap;
}
#cmp-table td {
  padding: 4px 4px;
  border-bottom: 1px solid #2a2a3e;
  color: var(--muted);
  white-space: nowrap;
}
#cmp-table td.best { color: var(--green); font-weight: bold; }
#cmp-table td.worst { color: var(--red); }
#cmp-table .metric-name { color: var(--text); }

/* Bar charts */
.chart-section { display: flex; flex-direction: column; gap: 8px; }
.chart-metric { margin-bottom: 10px; }
.chart-metric-label {
  font-size: 10px;
  color: var(--blue);
  margin-bottom: 5px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}
.bar-row { display: flex; align-items: center; gap: 6px; margin-bottom: 4px; }
.bar-algo-name { font-size: 10px; color: var(--muted); width: 80px; flex-shrink: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar-track { flex: 1; height: 14px; background: var(--panel); border-radius: 3px; overflow: hidden; }
.bar-fill {
  height: 100%;
  border-radius: 3px;
  transition: width 0.5s ease;
  min-width: 2px;
}
.bar-val { font-size: 10px; color: var(--text); min-width: 40px; text-align: right; }

#cmp-placeholder {
  color: var(--muted);
  font-size: 12px;
  text-align: center;
  margin-top: 30px;
  line-height: 1.8;
}
</style>
</head>
<body>

<!-- Loading overlay -->
<div id="loading">
  <div class="spinner"></div>
  <div id="load-msg">Computing…</div>
  <div id="load-progress"></div>
</div>

<!-- Header -->
<div id="header">
  <h1>⬡ Moving Target Search — Algorithm Visualiser</h1>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('single')">Single Algorithm</button>
    <button class="tab-btn"        onclick="switchTab('compare')">Compare All</button>
  </div>
</div>

<!-- ════════════════════════════════════════════════
     SINGLE VIEW
════════════════════════════════════════════════ -->
<div id="view-single">

  <!-- Canvas area -->
  <div id="single-left">
    <div style="display:flex;gap:12px;font-size:11px;color:var(--muted);">
      <span>● Agent</span><span>★ Target</span>
      <span style="color:var(--green);">● At target</span>
    </div>
    <div id="single-canvas-wrap">
      <canvas id="single-canvas" width="512" height="512"></canvas>
    </div>
    <div class="step-row">
      <input type="range" id="s-step-slider" min="0" max="0" value="0">
      <span class="step-lbl" id="s-step-lbl">0 / 0</span>
    </div>
    <div class="pb-row">
      <button onclick="sPrev()">◀</button>
      <button class="btn-play" id="s-btn-play" onclick="sTogglePlay()">▶ Play</button>
      <button onclick="sNext()">▶</button>
      <button onclick="sReset()">↩ Reset</button>
    </div>
    <div class="status-bar" id="s-status">Select an algorithm on the right, then press RUN.</div>
  </div>

  <!-- Controls -->
  <div id="single-right">
    <div>
      <div class="panel-title">Algorithm</div>
      <label class="algo-opt"><input type="radio" name="salgo" value="naive1"> 1: Repair / Chase</label>
      <label class="algo-opt"><input type="radio" name="salgo" value="naive2" checked> 2: Full Re-plan</label>
      <label class="algo-opt"><input type="radio" name="salgo" value="incremental"> 3: Incremental LaCAM★</label>
    </div>

    <div>
      <div class="panel-title">Parameters</div>
      <div class="slider-row">
        <div class="slider-hdr"><span>Agents</span><span id="s-lbl-agents">20</span></div>
        <input type="range" id="s-sl-agents" min="5" max="100" step="5" value="20"
               oninput="document.getElementById('s-lbl-agents').textContent=this.value"
               style="accent-color:var(--green)">
      </div>
      <div class="slider-row">
        <div class="slider-hdr"><span>Max Steps</span><span id="s-lbl-steps">80</span></div>
        <input type="range" id="s-sl-steps" min="10" max="500" step="10" value="80"
               oninput="document.getElementById('s-lbl-steps').textContent=this.value"
               style="accent-color:var(--green)">
      </div>
    </div>

    <button class="btn-run" id="s-btn-run" onclick="sRun()">▶ RUN ALGORITHM</button>

    <div>
      <div class="panel-title">Animation Speed</div>
      <div class="slider-row">
        <div class="slider-hdr"><span>Speed</span><span id="s-lbl-speed">8 fps</span></div>
        <input type="range" id="s-sl-speed" min="1" max="20" step="1" value="8"
               oninput="document.getElementById('s-lbl-speed').textContent=this.value+' fps'; if(sState.playing){sStopPlay();sStartPlay();}"
               style="accent-color:var(--orange)">
      </div>
    </div>

    <div>
      <div class="panel-title">Stats</div>
      <div id="single-stats">No result yet.
Run an algorithm to see stats.</div>
    </div>
  </div>
</div><!-- /view-single -->


<!-- ════════════════════════════════════════════════
     COMPARE VIEW
════════════════════════════════════════════════ -->
<div id="view-compare">

  <!-- Top control bar -->
  <div id="compare-top">
    <label>Agents:
      <input type="range" id="c-sl-agents" min="5" max="50" step="5" value="20"
             oninput="document.getElementById('c-lbl-agents').textContent=this.value">
      <strong id="c-lbl-agents">20</strong>
    </label>
    <label>Max Steps:
      <input type="range" id="c-sl-steps" min="10" max="200" step="10" value="80"
             oninput="document.getElementById('c-lbl-steps').textContent=this.value">
      <strong id="c-lbl-steps">80</strong>
    </label>
    <button class="btn-run" id="c-btn-run" onclick="cRunAll()">▶ RUN ALL 3 ALGORITHMS</button>
    <span class="cmp-note">Tip: keep agents ≤ 30 for faster compare runs</span>
  </div>

  <div id="compare-body">

    <!-- 3-column canvas grid + playback -->
    <div id="compare-left">
      <div id="grid-2x2">
        <div class="algo-cell cell-naive1">
          <div class="algo-cell-label">1: Repair / Chase</div>
          <canvas id="c-canvas-naive1"></canvas>
        </div>
        <div class="algo-cell cell-naive2">
          <div class="algo-cell-label">2: Full Re-plan</div>
          <canvas id="c-canvas-naive2"></canvas>
        </div>
        <div class="algo-cell cell-incremental">
          <div class="algo-cell-label">3: Incremental LaCAM★</div>
          <canvas id="c-canvas-incremental"></canvas>
        </div>
      </div>

      <!-- Playback controls -->
      <div id="compare-pb">
        <button onclick="cPrev()">◀</button>
        <button class="btn-play" id="c-btn-play" onclick="cTogglePlay()">▶ Sync</button>
        <button onclick="cNext()">▶</button>
        <button onclick="cReset()">↩</button>
        <input type="range" id="c-step-slider" min="0" max="0" value="0">
        <span class="step-lbl" id="c-step-lbl">0 / 0</span>
      </div>
      <!-- Proportional play row -->
      <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;flex-wrap:wrap;">
        <button id="c-btn-prop" onclick="cToggleProp()"
                style="background:var(--orange);color:var(--bg);font-weight:bold;border:none;min-width:160px;">
          ⏱ Proportional Play
        </button>
        <span style="font-size:10px;color:var(--muted);">
          Each canvas moves at its real computation speed.
          Faster algorithm = faster canvas.
        </span>
      </div>
      <!-- Per-algo progress bars (shown during proportional play) -->
      <div id="prop-progress" style="display:none;flex-direction:column;gap:3px;font-size:10px;color:var(--muted);">
        <div style="display:flex;gap:6px;align-items:center;">
          <span style="width:52px;color:var(--algo1)">Repair</span>
          <div style="flex:1;height:6px;background:var(--panel);border-radius:3px;overflow:hidden;">
            <div id="prog-naive1" style="height:100%;width:0%;background:var(--algo1);transition:width 0.1s;"></div></div>
          <span id="prog-lbl-naive1"      style="width:32px;text-align:right">0%</span></div>
        <div style="display:flex;gap:6px;align-items:center;">
          <span style="width:52px;color:var(--algo2)">Re-plan</span>
          <div style="flex:1;height:6px;background:var(--panel);border-radius:3px;overflow:hidden;">
            <div id="prog-naive2" style="height:100%;width:0%;background:var(--algo2);transition:width 0.1s;"></div></div>
          <span id="prog-lbl-naive2"      style="width:32px;text-align:right">0%</span></div>
        <div style="display:flex;gap:6px;align-items:center;">
          <span style="width:52px;color:var(--algo4)">Inc★</span>
          <div style="flex:1;height:6px;background:var(--panel);border-radius:3px;overflow:hidden;">
            <div id="prog-incremental" style="height:100%;width:0%;background:var(--algo4);transition:width 0.1s;"></div></div>
          <span id="prog-lbl-incremental" style="width:32px;text-align:right">0%</span></div>
      </div>
      <div class="compare-status" id="c-status">Run all algorithms to start.</div>
    </div>

    <!-- Stats + charts -->
    <div id="compare-right">
      <div id="cmp-placeholder">
        Press <strong style="color:var(--green)">RUN ALL 3 ALGORITHMS</strong><br>
        to see side-by-side results<br>and comparison charts.
      </div>
      <div id="cmp-results" style="display:none">
        <div class="panel-title">Comparison Table</div>
        <table id="cmp-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th style="color:var(--algo1)">Repair</th>
              <th style="color:var(--algo2)">Re-plan</th>
              <th style="color:var(--algo4)">Inc★</th>
            </tr>
          </thead>
          <tbody id="cmp-tbody"></tbody>
        </table>

        <div style="height:1px;background:var(--border);margin:4px 0;"></div>

        <div class="panel-title">Bar Charts</div>
        <div class="chart-section" id="cmp-charts"></div>
      </div>
    </div>

  </div>
</div><!-- /view-compare -->

<!-- ════════════════════════════════════════════════
     JAVASCRIPT
════════════════════════════════════════════════ -->
<script>
'use strict';

// ── Colour palettes ──────────────────────────────────────────
const TAB20 = [
  '#1f77b4','#aec7e8','#ff7f0e','#ffbb78',
  '#2ca02c','#98df8a','#d62728','#ff9896',
  '#9467bd','#c5b0d5','#8c564b','#c49c94',
  '#e377c2','#f7b6d2','#7f7f7f','#c7c7c7',
  '#bcbd22','#dbdb8d','#17becf','#9edae5',
];
const ALGO_COLORS = {
  naive1: '#89b4fa', naive2: '#fab387', incremental: '#f38ba8'
};
const ALGO_ORDER = ['naive1', 'naive2', 'incremental'];
const ALGO_SHORT = { naive1: 'Repair', naive2: 'Re-plan', incremental: 'Inc★' };

const agentColor = i => TAB20[i % TAB20.length];

// ── Shared map data ──────────────────────────────────────────
let mapData = null;

// Per-canvas grid background caches (WeakMap: canvas → offscreen canvas)
const bgCaches = new WeakMap();

// ── Single-view state ────────────────────────────────────────
const sState = {
  solution: null, traj: null, step: 0, playing: false, timer: null,
};

// ── Compare-view state ───────────────────────────────────────
const cState = {
  results: null, traj: null, step: 0, playing: false, timer: null,
};

// ── DPI-aware canvas fitting ─────────────────────────────────
// Sets canvas pixel size = CSS display size × devicePixelRatio,
// then rebuilds the grid background cache for that canvas.
function fitCanvas(cv) {
  const dpr  = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const W = Math.round(rect.width  * dpr);
  const H = Math.round(rect.height * dpr);
  if (cv.width === W && cv.height === H) return;   // already correct size
  cv.width  = W;
  cv.height = H;
  buildBgCache(cv);
}

function buildBgCache(cv) {
  if (!mapData) return;
  const W  = cv.width,        H  = cv.height;
  const GW = mapData.width,   GH = mapData.height;
  const csX = W / GW,         csY = H / GH;

  const bg  = document.createElement('canvas');
  bg.width  = W;  bg.height = H;
  const gc  = bg.getContext('2d');

  for (let y = 0; y < GH; y++) {
    for (let x = 0; x < GW; x++) {
      gc.fillStyle = mapData.grid[y][x] ? '#2a2a3e' : '#0d0d17';
      gc.fillRect(Math.round(x*csX), Math.round(y*csY),
                  Math.ceil(csX),    Math.ceil(csY));
    }
  }
  // Grid lines at physical-pixel boundaries
  gc.strokeStyle = 'rgba(100,110,140,0.20)';
  gc.lineWidth   = 1;
  for (let x = 0; x <= GW; x++) {
    const px = Math.round(x * csX);
    gc.beginPath(); gc.moveTo(px, 0); gc.lineTo(px, H); gc.stroke();
  }
  for (let y = 0; y <= GH; y++) {
    const py = Math.round(y * csY);
    gc.beginPath(); gc.moveTo(0, py); gc.lineTo(W, py); gc.stroke();
  }
  bgCaches.set(cv, bg);
}

function fitAllCanvases() {
  [sCanvas, ...Object.values(cCanvases)].forEach(cv => {
    fitCanvas(cv);
    if (!bgCaches.has(cv)) buildBgCache(cv);
  });
}

// ── Drawing helpers ──────────────────────────────────────────
function drawCircle(ctx, cx, cy, r, color) {
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.55)';
  ctx.lineWidth = Math.max(0.8, r * 0.12);
  ctx.stroke();
}

function drawStar(ctx, cx, cy, outerR, innerR, color) {
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {
    const angle = (i * Math.PI / 5) - Math.PI / 2;
    const r     = i % 2 === 0 ? outerR : innerR;
    ctx.lineTo(cx + r * Math.cos(angle), cy + r * Math.sin(angle));
  }
  ctx.closePath();
  ctx.fillStyle   = color;
  ctx.fill();
  ctx.strokeStyle = 'rgba(0,0,0,0.45)';
  ctx.lineWidth   = 0.7;
  ctx.stroke();
}

// ── Core frame renderer ──────────────────────────────────────
// Uses the canvas's OWN pixel size (after fitCanvas) for all sizing,
// so rendering is always 1-to-1 with the physical display pixels.
function renderFrame(cv, solution, traj, step) {
  const ctx = cv.getContext('2d');
  const W   = cv.width,          H   = cv.height;
  const GW  = mapData ? mapData.width  : 32;
  const GH  = mapData ? mapData.height : 32;
  const csX = W / GW;            // physical pixels per grid column
  const csY = H / GH;            // physical pixels per grid row
  const r   = Math.max(3, Math.min(csX, csY) * 0.36);

  // 1. Background grid (from per-canvas cache)
  const bg = bgCaches.get(cv);
  if (bg) ctx.drawImage(bg, 0, 0);
  else   { ctx.fillStyle = '#181825'; ctx.fillRect(0, 0, W, H); }

  if (!solution || !traj) return 0;

  const agentFrame  = solution[Math.min(step, solution.length - 1)];
  const tStep       = Math.min(step, traj.length - 1);
  const targetFrame = traj[tStep];
  const n = agentFrame.length;

  // Helper: grid coords → canvas pixel coords (centre of cell)
  const px = (gy, gx) => [gx * csX + csX * 0.5, gy * csY + csY * 0.5];

  // 2. Agent→target lines (only for small agent counts)
  if (n <= 35) {
    ctx.lineWidth = Math.max(1, r * 0.18);
    for (let i = 0; i < n; i++) {
      const [ax, ay] = px(agentFrame[i][0],  agentFrame[i][1]);
      const [tx, ty] = px(targetFrame[i][0], targetFrame[i][1]);
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(tx, ty);
      ctx.strokeStyle = agentColor(i) + '55';
      ctx.stroke();
    }
  }

  // 3. Targets (stars)
  for (let i = 0; i < n; i++) {
    const [cx, cy] = px(targetFrame[i][0], targetFrame[i][1]);
    drawStar(ctx, cx, cy, r * 1.15, r * 0.44, agentColor(i));
  }

  // 4. Agents (circles) — bright ring when at target
  let reached = 0;
  for (let i = 0; i < n; i++) {
    const [ay, ax] = agentFrame[i];
    const [ty, tx] = targetFrame[i];
    const [cx, cy] = px(ay, ax);
    if (ay === ty && ax === tx) {
      reached++;
      ctx.beginPath(); ctx.arc(cx, cy, r + 3, 0, Math.PI * 2);
      ctx.strokeStyle = '#a6e3a1';
      ctx.lineWidth   = Math.max(1.5, r * 0.22);
      ctx.stroke();
    }
    drawCircle(ctx, cx, cy, r, agentColor(i));
  }
  return reached;
}

// ════════════════════════════════════════════════════════════
// TAB SWITCHING
// ════════════════════════════════════════════════════════════
function switchTab(tab) {
  document.querySelectorAll('.tab-btn').forEach((b,i) =>
    b.classList.toggle('active', (i===0) === (tab==='single')));
  document.getElementById('view-single').style.display  = tab==='single' ? 'flex' : 'none';
  document.getElementById('view-compare').style.display = tab==='compare'? 'flex' : 'none';
}

// ════════════════════════════════════════════════════════════
// SINGLE VIEW
// ════════════════════════════════════════════════════════════
const sCanvas = document.getElementById('single-canvas');

function sSetStep(s) {
  sState.step = Math.max(0, Math.min(s, sState.solution ? sState.solution.length - 1 : 0));
  document.getElementById('s-step-slider').value = sState.step;
  const total   = sState.solution ? sState.solution.length - 1 : 0;
  const reached = renderFrame(sCanvas, sState.solution, sState.traj, sState.step);
  const n       = sState.solution ? sState.solution[0].length : 0;
  const ts      = Math.min(sState.step, (sState.traj||[]).length - 1);
  document.getElementById('s-step-lbl').textContent = `${sState.step} / ${total}`;
  document.getElementById('s-status').textContent =
    `Step ${sState.step}/${total}  ·  Agents at target: ${reached}/${n}  ·  Traj step: ${ts}/${(sState.traj||[]).length-1}`;
}

function sStopPlay() {
  sState.playing = false;
  clearInterval(sState.timer);
  document.getElementById('s-btn-play').textContent = '▶ Play';
}

function sStartPlay() {
  if (!sState.solution) return;
  sState.playing = true;
  document.getElementById('s-btn-play').textContent = '⏸ Pause';
  const fps = parseInt(document.getElementById('s-sl-speed').value);
  sState.timer = setInterval(() => {
    if (sState.step >= sState.solution.length - 1) { sStopPlay(); return; }
    sSetStep(sState.step + 1);
  }, Math.round(1000 / fps));
}

function sTogglePlay() {
  if (sState.playing) sStopPlay(); else sStartPlay();
}
function sPrev()  { sStopPlay(); sSetStep(sState.step - 1); }
function sNext()  { sStopPlay(); sSetStep(sState.step + 1); }
function sReset() { sStopPlay(); sSetStep(0); }

document.getElementById('s-step-slider').addEventListener('input', e => {
  sStopPlay(); sSetStep(parseInt(e.target.value));
});

async function sRun() {
  sStopPlay();
  const algo    = document.querySelector('input[name=salgo]:checked').value;
  const agents  = parseInt(document.getElementById('s-sl-agents').value);
  const steps   = parseInt(document.getElementById('s-sl-steps').value);
  const names   = {naive1:'Repair/Chase',naive2:'Full Re-plan',incremental:'Incremental LaCAM★'};

  showLoading(`Running ${names[algo]}…`, `${agents} agents · ${steps} steps`);
  document.getElementById('s-btn-run').disabled = true;

  try {
    const resp = await fetch('/api/run', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({algorithm:algo, agents, steps}),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    sState.solution = data.solution;
    sState.traj     = data.trajectory;

    const total = data.solution.length - 1;
    const sl = document.getElementById('s-step-slider');
    sl.max = total; sl.value = 0;
    sSetStep(0);

    const st  = data.stats;
    const pct = (st.agents_reached / Math.max(st.total_agents,1)*100).toFixed(1);
    document.getElementById('single-stats').textContent =
      `Algorithm  : ${data.algorithm.toUpperCase()}\n`+
      `Steps run  : ${total}\n`+
      `Reached    : ${st.agents_reached}/${st.total_agents} (${pct}%)\n`+
      `Sum of Cost: ${st.sum_of_costs}\n`+
      `LaCAM calls: ${st.num_lacam_calls}\n`+
      `Total time : ${st.total_time_ms} ms\n`+
      `Avg / call : ${(st.total_time_ms/Math.max(st.num_lacam_calls,1)).toFixed(1)} ms\n`+
      `Status     : ${st.total_task_timeout?'TIMEOUT':'OK'}`;
  } catch(e) {
    document.getElementById('s-status').textContent = 'Error: ' + e.message;
  } finally {
    hideLoading();
    document.getElementById('s-btn-run').disabled = false;
  }
}

// ════════════════════════════════════════════════════════════
// COMPARE VIEW
// ════════════════════════════════════════════════════════════
const cCanvases = {
  naive1:      document.getElementById('c-canvas-naive1'),
  naive2:      document.getElementById('c-canvas-naive2'),
  incremental: document.getElementById('c-canvas-incremental'),
};

function cDrawAllFrames(step) {
  if (!cState.results || !cState.traj) return;
  const statuses = [];
  for (const key of ALGO_ORDER) {
    const sol = cState.results[key]?.solution;
    if (!sol) continue;
    const s = Math.min(step, sol.length - 1);
    const reached = renderFrame(cCanvases[key], sol, cState.traj, s);
    const n = sol[0].length;
    statuses.push(`${ALGO_SHORT[key]}: ${reached}/${n}`);
  }

  const maxLen = Math.max(...ALGO_ORDER.map(k => (cState.results[k]?.solution||[]).length));
  const total = maxLen - 1;
  document.getElementById('c-step-lbl').textContent = `${step} / ${total}`;
  document.getElementById('c-status').textContent   = statuses.join('   ·   ');
}

function cSetStep(s) {
  const maxLen = cState.results
    ? Math.max(...ALGO_ORDER.map(k => (cState.results[k]?.solution||[]).length))
    : 1;
  cState.step = Math.max(0, Math.min(s, maxLen - 1));
  document.getElementById('c-step-slider').value = cState.step;
  cDrawAllFrames(cState.step);
}

function cStopPlay() {
  cState.playing = false;
  clearInterval(cState.timer);
  document.getElementById('c-btn-play').textContent = '▶ Play All';
}

function cStartPlay() {
  if (!cState.results) return;
  cState.playing = true;
  document.getElementById('c-btn-play').textContent = '⏸ Pause';
  const maxLen = Math.max(...ALGO_ORDER.map(k => (cState.results[k]?.solution||[]).length));
  cState.timer = setInterval(() => {
    if (cState.step >= maxLen - 1) { cStopPlay(); return; }
    cSetStep(cState.step + 1);
  }, 125);   // ~8 fps fixed for compare (avoids stutter with 4 canvases)
}

function cTogglePlay() {
  cStopProp();
  if (cState.playing) cStopPlay(); else cStartPlay();
}
function cPrev()  { cStopPlay(); cStopProp(); cSetStep(cState.step - 1); }
function cNext()  { cStopPlay(); cStopProp(); cSetStep(cState.step + 1); }
function cReset() { cStopPlay(); cStopProp(); cSetStep(0); }

document.getElementById('c-step-slider').addEventListener('input', e => {
  cStopPlay(); cStopProp(); cSetStep(parseInt(e.target.value));
});

// ── Proportional-speed playback ──────────────────────────────
// Each algorithm's canvas animates at a speed proportional to
// its total computation time.  The slowest algo takes TARGET_MS;
// all others finish proportionally sooner.
const TARGET_MS   = 10_000;   // slowest algo plays back in 10 s
const MIN_STEP_MS = 16;       // floor to keep animation visible

const propTimers = {};   // key → timeoutId

function cStopProp() {
  for (const id of Object.values(propTimers)) clearTimeout(id);
  for (const k in propTimers) delete propTimers[k];
  document.getElementById('c-btn-prop').textContent = '⏱ Proportional Play';
  document.getElementById('prop-progress').style.display = 'none';
}

function cToggleProp() {
  if (Object.keys(propTimers).length > 0) { cStopProp(); return; }
  if (!cState.results) return;
  cStopPlay();   // stop sync playback first

  // Scale factor: slowest algo → TARGET_MS
  const maxTime = Math.max(...ALGO_ORDER.map(k =>
    cState.results[k].stats.total_time_ms || 1));
  const scale = TARGET_MS / maxTime;

  document.getElementById('c-btn-prop').textContent = '⏹ Stop';
  document.getElementById('prop-progress').style.display = 'flex';

  // Reset all canvases to step 0 first
  for (const k of ALGO_ORDER) renderFrame(cCanvases[k], cState.results[k].solution, cState.traj, 0);
  cState.step = 0;
  document.getElementById('c-step-slider').value = 0;

  // Launch one independent timer chain per algorithm
  for (const k of ALGO_ORDER) {
    const sol      = cState.results[k].solution;
    const times    = cState.results[k].segment_times_ms || [];
    const total    = cState.results[k].stats.total_time_ms || 1;
    const numSteps = sol.length - 1;

    // Per-step delay: proportional to that step's actual compute time.
    // Steps with 0ms (e.g. Repair's execution steps) get MIN_STEP_MS.
    function stepDelay(s) {
      const raw = (times[s] || 0) * scale;
      return Math.max(raw, MIN_STEP_MS);
    }

    const bar    = document.getElementById(`prog-${k}`);
    const barLbl = document.getElementById(`prog-lbl-${k}`);

    let s = 0;
    function advance() {
      if (s >= numSteps) {
        if (bar) { bar.style.width = '100%'; barLbl.textContent = '✔'; }
        // Check if all done
        if (ALGO_ORDER.every(kk => !propTimers[kk])) cStopProp();
        return;
      }
      s++;
      renderFrame(cCanvases[k], sol, cState.traj, s);
      const pct = (s / numSteps * 100).toFixed(0);
      if (bar)    bar.style.width   = pct + '%';
      if (barLbl) barLbl.textContent = pct + '%';

      propTimers[k] = setTimeout(() => {
        delete propTimers[k];
        advance();
      }, stepDelay(s));
    }

    propTimers[k] = setTimeout(advance, MIN_STEP_MS);
  }
}

// Expose segment_times_ms in the API result dict
// (already added in backend; stored in cState.results[k].segment_times_ms)

async function cRunAll() {
  cStopPlay();
  const agents = parseInt(document.getElementById('c-sl-agents').value);
  const steps  = parseInt(document.getElementById('c-sl-steps').value);

  showLoading('Running all 3 algorithms…', `${agents} agents · ${steps} steps — please wait`);
  document.getElementById('c-btn-run').disabled = true;

  try {
    const resp = await fetch('/api/run-all', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({agents, steps}),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    cState.results = data.results;
    cState.traj    = data.trajectory;
    cState.step    = 0;

    const maxLen = Math.max(...ALGO_ORDER.map(k => data.results[k].solution.length));
    const total  = maxLen - 1;
    const csl = document.getElementById('c-step-slider');
    csl.max = total; csl.value = 0;

    cDrawAllFrames(0);
    renderCompareStats(data.results);

    document.getElementById('cmp-placeholder').style.display = 'none';
    document.getElementById('cmp-results').style.display     = 'block';

  } catch(e) {
    document.getElementById('c-status').textContent = 'Error: ' + e.message;
  } finally {
    hideLoading();
    document.getElementById('c-btn-run').disabled = false;
  }
}

// ── Stats table + bar charts ──────────────────────────────
function renderCompareStats(results) {
  // Build metrics array
  const metrics = [
    {
      key: 'soc', label: 'Sum of Costs', lowerBetter: true,
      vals: ALGO_ORDER.map(k => results[k].stats.sum_of_costs),
      fmt: v => v.toLocaleString(),
    },
    {
      key: 'time', label: 'Total Time (ms)', lowerBetter: true,
      vals: ALGO_ORDER.map(k => results[k].stats.total_time_ms),
      fmt: v => v.toFixed(0),
    },
    {
      key: 'avgcall', label: 'Avg ms / LaCAM call', lowerBetter: true,
      vals: ALGO_ORDER.map(k =>
        results[k].stats.total_time_ms / Math.max(results[k].stats.num_lacam_calls, 1)),
      fmt: v => v.toFixed(1),
    },
    {
      key: 'reached', label: 'Agents Reached (%)', lowerBetter: false,
      vals: ALGO_ORDER.map(k =>
        results[k].stats.agents_reached / Math.max(results[k].stats.total_agents, 1) * 100),
      fmt: v => {
        const k = ALGO_ORDER.find((_,i) => true); // just use index below
        return v.toFixed(1) + '%';
      },
    },
    {
      key: 'calls', label: 'LaCAM Calls', lowerBetter: true,
      vals: ALGO_ORDER.map(k => results[k].stats.num_lacam_calls),
      fmt: v => v.toString(),
    },
  ];

  // Table
  const tbody = document.getElementById('cmp-tbody');
  tbody.innerHTML = '';

  // Extra row: steps
  const stepsRow = `<tr>
    <td class="metric-name">Steps run</td>
    ${ALGO_ORDER.map(k => `<td>${results[k].solution.length - 1}</td>`).join('')}
  </tr>`;
  tbody.innerHTML += stepsRow;

  metrics.forEach(m => {
    const best  = m.lowerBetter ? Math.min(...m.vals) : Math.max(...m.vals);
    const worst = m.lowerBetter ? Math.max(...m.vals) : Math.min(...m.vals);
    const cells = m.vals.map((v,i) => {
      const cls = v === best ? 'best' : (v === worst ? 'worst' : '');
      return `<td class="${cls}">${m.fmt(v, i)}</td>`;
    }).join('');
    tbody.innerHTML += `<tr><td class="metric-name">${m.label}</td>${cells}</tr>`;
  });

  // Status row
  const statusRow = `<tr>
    <td class="metric-name">Status</td>
    ${ALGO_ORDER.map(k =>
      `<td ${results[k].stats.total_task_timeout ? 'class="worst"':''}>${results[k].stats.total_task_timeout?'TIMEOUT':'OK'}</td>`
    ).join('')}
  </tr>`;
  tbody.innerHTML += statusRow;

  // Bar charts (3 key metrics)
  const chartMetrics = [
    { label: 'Sum of Costs ↓',        key: 'soc',     lowerBetter: true },
    { label: 'Total Time (ms) ↓',     key: 'time',    lowerBetter: true },
    { label: 'Agents Reached (%) ↑',  key: 'reached', lowerBetter: false },
  ];
  const chartVals = {
    soc:     ALGO_ORDER.map(k => results[k].stats.sum_of_costs),
    time:    ALGO_ORDER.map(k => results[k].stats.total_time_ms),
    reached: ALGO_ORDER.map(k =>
      results[k].stats.agents_reached / Math.max(results[k].stats.total_agents,1) * 100),
  };

  const chartsEl = document.getElementById('cmp-charts');
  chartsEl.innerHTML = '';

  chartMetrics.forEach(cm => {
    const vals = chartVals[cm.key];
    const maxV = Math.max(...vals) || 1;

    const div = document.createElement('div');
    div.className = 'chart-metric';
    div.innerHTML = `<div class="chart-metric-label">${cm.label}</div>`;

    ALGO_ORDER.forEach((k, i) => {
      const v   = vals[i];
      const pct = (v / maxV * 100).toFixed(1);
      // For lower-better: best (lowest) = widest bar looks wrong.
      // Instead, for lower-better show bars inverted: (1 - v/max)
      const barPct = cm.lowerBetter
        ? ((maxV - v) / maxV * 100).toFixed(1)
        : pct;
      const best = cm.lowerBetter
        ? (v === Math.min(...vals))
        : (v === Math.max(...vals));

      div.innerHTML += `
        <div class="bar-row">
          <span class="bar-algo-name" title="${ALGO_SHORT[k]}">${ALGO_SHORT[k]}</span>
          <div class="bar-track">
            <div class="bar-fill" style="width:${barPct}%;background:${ALGO_COLORS[k]};${best?'box-shadow:0 0 4px '+ALGO_COLORS[k]:''}"></div>
          </div>
          <span class="bar-val" style="${best?'color:var(--green);font-weight:bold':''}">${cm.key==='reached'?v.toFixed(1)+'%':v.toFixed(cm.key==='time'?0:0)}</span>
        </div>`;
    });
    chartsEl.appendChild(div);
  });
}

// ── Loading helpers ───────────────────────────────────────
function showLoading(msg, progress='') {
  document.getElementById('load-msg').textContent      = msg;
  document.getElementById('load-progress').textContent = progress;
  document.getElementById('loading').classList.add('show');
}
function hideLoading() {
  document.getElementById('loading').classList.remove('show');
}

// ── Initialise: load map, fit canvases, set up auto-resize ───
(async function init() {
  try {
    const resp = await fetch('/api/map');
    mapData = await resp.json();

    // Wait one paint frame so the browser has finalised layout sizes
    // before we read getBoundingClientRect().
    await new Promise(r => requestAnimationFrame(r));

    fitAllCanvases();

    // Draw empty grids
    renderFrame(sCanvas, null, null, 0);
    for (const cv of Object.values(cCanvases)) renderFrame(cv, null, null, 0);

    // Auto-refit + redraw whenever a container changes size
    const ro = new ResizeObserver(() => {
      fitAllCanvases();
      renderFrame(sCanvas, sState.solution, sState.traj, sState.step);
      if (cState.results) cDrawAllFrames(cState.step);
      else for (const cv of Object.values(cCanvases)) renderFrame(cv, null, null, 0);
    });
    ro.observe(document.getElementById('single-canvas-wrap'));
    ro.observe(document.getElementById('grid-2x2'));

  } catch(e) {
    document.getElementById('s-status').textContent = 'Failed to load map: ' + e.message;
  }
})();
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MTS Algorithm Visualiser")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()

    print(f"\n{'='*55}")
    print(f"  MTS Visualiser  →  http://localhost:{args.port}")
    print(f"  Open that URL in your browser.")
    print(f"  Press Ctrl+C to quit.")
    print(f"{'='*55}\n")

    app.run(host="0.0.0.0", port=args.port, debug=False)
