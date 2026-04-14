#!/usr/bin/env python3
"""Generate an interactive HTML trace dashboard from PinchBench merged traces.

Usage:
    python3 scripts/generate_trace_dashboard.py --results-dir results [--run-id 0027] [--output trace_dashboard.html]

Features:
- Summary statistics bar
- Pie charts: LLM vs tool time, prefill vs decode vs tool, tool breakdown
- Gantt chart with prefill/decode split, sub-agent rows, overlap handling
- Cache hit rate timeline curves
- Per-task cache hit + input tokens dual-axis chart
- Collapsible task summary cards
"""

import argparse
import json
import sys
from pathlib import Path


# ── Color palette ──────────────────────────────────────────────────────────
TOOL_COLORS = {
    "exec": "#4caf50", "bash": "#4caf50",
    "read": "#29b6f6", "Read": "#29b6f6",
    "write": "#ff5722", "Write": "#ff5722",
    "Edit": "#ff9800", "Grep": "#ab47bc", "Glob": "#00bcd4",
    "Agent": "#f44336", "memory_search": "#9e9e9e", "memory_save": "#9e9e9e",
    "TodoWrite": "#9e9e9e", "TaskCreate": "#9e9e9e", "TaskUpdate": "#9e9e9e",
    "AskUserQuestion": "#e91e63", "Skill": "#795548",
    "web_search": "#009688", "WebSearch": "#009688",
    "web_fetch": "#009688", "WebFetch": "#009688",
    "NotebookEdit": "#ff5722",
    "EnterPlanMode": "#9e9e9e", "ExitPlanMode": "#9e9e9e",
    "process": "#78909c", "read_file": "#29b6f6", "write_file": "#ff5722",
}
PREFILL_COLOR = "#1565c0"
DECODE_COLOR = "#42a5f5"
SUB_AGENT_BG = "#e8eaf6"
UNKNOWN_TOOL_COLOR = "#e91e63"


def tool_color(name):
    return TOOL_COLORS.get(name, UNKNOWN_TOOL_COLOR)


def load_data(results_dir, run_id, model):
    """Load merged trace and summary data."""
    results_dir = Path(results_dir)

    # Load merged trace
    merged_path = results_dir / f"{run_id}_merged_trace.jsonl"
    events = []
    if merged_path.exists():
        for line in merged_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
    else:
        # Fallback: read from per-task traces
        traces_dir = results_dir / "traces"
        if traces_dir.exists():
            for tp in sorted(traces_dir.glob("*/trace.jsonl")):
                task_id = tp.parent.name
                for line in tp.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        entry = json.loads(line)
                        if "_summary" not in entry:
                            entry["task_id"] = task_id
                            events.append(entry)

    # Load summary
    summary_path = results_dir / f"{run_id}_trace_summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    return events, summary


def generate_html(events, summary, run_id, model):
    """Generate self-contained HTML dashboard."""

    global_data = summary.get("global", {})
    per_task = summary.get("per_task", [])
    cache_timeline = summary.get("cache_timeline", [])

    # Group events by task
    tasks_events = {}
    for ev in events:
        tid = ev.get("task_id", "unknown")
        if tid not in tasks_events:
            tasks_events[tid] = []
        tasks_events[tid].append(ev)

    # Sort task IDs
    sorted_task_ids = sorted(tasks_events.keys())

    # Compute per-task offsets (relative to task start)
    task_gantt_data = []
    for tid in sorted_task_ids:
        evts = tasks_events[tid]
        if not evts:
            continue

        # Parse timestamps, compute offsets
        ts_list = []
        for e in evts:
            try:
                ts = e.get("start_ts", "")
                if ts:
                    from datetime import datetime
                    dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f")
                    ts_list.append(dt.timestamp())
            except Exception:
                pass

        if not ts_list:
            continue

        t0 = min(ts_list)
        t1 = max(ts_list)
        duration = t1 - t0 if t1 > t0 else 1

        # Build Gantt events with offsets
        gantt_events = []
        for e in evts:
            try:
                ts = e.get("start_ts", "")
                if not ts:
                    continue
                from datetime import datetime
                dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f")
                offset = (dt.timestamp() - t0)
            except Exception:
                offset = 0

            try:
                end_ts = e.get("end_ts", "")
                if end_ts:
                    from datetime import datetime
                    dt2 = datetime.strptime(end_ts, "%Y-%m-%d %H:%M:%S.%f")
                    dur = (dt2.timestamp() - dt.timestamp()) * 1000
                else:
                    dur = e.get("total_ms", 0)
            except Exception:
                dur = e.get("total_ms", 0)

            if dur <= 0:
                dur = 100  # minimum width

            gantt_events.append({
                "type": e.get("type", ""),
                "tool_name": e.get("tool_name", ""),
                "agent_type": e.get("agent_type", "main"),
                "offset_sec": round(offset, 3),
                "duration_ms": dur,
                "row": e.get("row", 0),
                "ttft_ms": e.get("ttft_ms", 0),
                "decode_ms": e.get("decode_ms", 0),
                "total_ms": e.get("total_ms", 0),
                "input_tokens": e.get("input_tokens", 0),
                "output_tokens": e.get("output_tokens", 0),
                "cache_hit_rate": e.get("cache_hit_rate", 0),
                "input_prompt": e.get("input_prompt", ""),
                "output_text": e.get("output_text", ""),
                "tool_input": e.get("tool_input", {}),
                "tool_output": e.get("tool_output", ""),
                "is_error": e.get("is_error", False),
                "score": e.get("score", 0),
                "thinking": e.get("thinking", ""),
            })

        # Find score from summary
        task_summary = next((s for s in per_task if s.get("task_id") == tid), {})
        task_gantt_data.append({
            "task_id": tid,
            "duration_sec": round(duration, 1),
            "events": gantt_events,
            "score": task_summary.get("score", 0),
            "summary": task_summary,
        })

    # Find max duration for scaling
    max_duration = max((t["duration_sec"] for t in task_gantt_data), default=1)
    if max_duration <= 0:
        max_duration = 1

    # Convert data to JSON for embedding
    gantt_json = json.dumps(task_gantt_data, ensure_ascii=False)
    global_json = json.dumps(global_data, ensure_ascii=False)
    cache_tl_json = json.dumps(cache_timeline, ensure_ascii=False)
    per_task_json = json.dumps(per_task, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PinchBench Trace Dashboard — Run {run_id}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1a2e; color: #e0e0e0; }}
.container {{ max-width: 1400px; margin: 0 auto; padding: 20px; }}

/* Summary bar */
.summary-bar {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }}
.stat-card {{ background: #16213e; border-radius: 8px; padding: 16px; text-align: center; border: 1px solid #0f3460; }}
.stat-card .value {{ font-size: 28px; font-weight: bold; color: #e94560; }}
.stat-card .label {{ font-size: 12px; color: #888; margin-top: 4px; }}

/* Section */
.section {{ background: #16213e; border-radius: 8px; padding: 20px; margin-bottom: 20px; border: 1px solid #0f3460; }}
.section h2 {{ font-size: 18px; margin-bottom: 16px; color: #e94560; border-bottom: 1px solid #0f3460; padding-bottom: 8px; }}

/* Charts row */
.charts-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 20px; margin-bottom: 20px; }}
.chart-container {{ background: #16213e; border-radius: 8px; padding: 20px; border: 1px solid #0f3460; }}
.chart-container h3 {{ font-size: 14px; margin-bottom: 12px; color: #aaa; }}
canvas {{ max-width: 100%; }}

/* Gantt */
.gantt-container {{ overflow-x: auto; }}
.gantt-task {{ margin-bottom: 8px; }}
.gantt-header {{ display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }}
.gantt-header .task-name {{ font-weight: 600; font-size: 13px; min-width: 220px; }}
.gantt-header .score {{ font-size: 12px; padding: 2px 8px; border-radius: 4px; }}
.gantt-header .score.high {{ background: #1b5e20; color: #a5d6a7; }}
.gantt-header .score.mid {{ background: #f57f17; color: #fff9c4; }}
.gantt-header .score.low {{ background: #b71c1c; color: #ffcdd2; }}
.gantt-header .duration {{ font-size: 12px; color: #888; }}
.gantt-bars {{ position: relative; }}
.gantt-row {{ position: relative; height: 20px; margin: 1px 0; }}
.gantt-bar {{ position: absolute; height: 18px; border-radius: 3px; cursor: pointer; display: flex; align-items: center; font-size: 10px; color: rgba(255,255,255,0.9); overflow: hidden; white-space: nowrap; text-overflow: ellipsis; padding: 0 4px; min-width: 2px; }}
.gantt-bar.prefill {{ background: {PREFILL_COLOR}; }}
.gantt-bar.decode {{ background: {DECODE_COLOR}; }}
.gantt-bar.tool {{ background: var(--tool-color); }}
.gantt-bar.sub-agent {{ background: {SUB_AGENT_BG}; border: 1px dashed #5c6bc0; }}
.gantt-bar:hover {{ opacity: 0.8; outline: 2px solid #fff; z-index: 10; }}
.sub-agent-label {{ font-size: 10px; color: #5c6bc0; margin-left: 220px; margin-bottom: 2px; }}
.gantt-scale {{ display: flex; margin-left: 220px; margin-top: 4px; border-top: 1px solid #333; padding-top: 4px; }}
.gantt-scale span {{ font-size: 10px; color: #666; flex-shrink: 0; }}

/* Tooltip */
.tooltip {{ position: fixed; background: #0d1b2a; border: 1px solid #1b5e20; border-radius: 6px; padding: 12px; font-size: 12px; max-width: 400px; z-index: 1000; pointer-events: none; box-shadow: 0 4px 20px rgba(0,0,0,0.5); }}
.tooltip .title {{ font-weight: bold; margin-bottom: 6px; color: #e94560; }}
.tooltip .row {{ display: flex; justify-content: space-between; padding: 2px 0; }}
.tooltip .label {{ color: #888; }}
.tooltip .val {{ color: #e0e0e0; font-family: monospace; }}

/* Task summaries */
.task-summary {{ background: #1a1a2e; border-radius: 6px; margin-bottom: 8px; border: 1px solid #0f3460; }}
.task-summary-header {{ display: flex; align-items: center; padding: 10px 16px; cursor: pointer; gap: 8px; }}
.task-summary-header:hover {{ background: #16213e; }}
.task-summary-header .arrow {{ transition: transform 0.2s; font-size: 12px; }}
.task-summary-header.open .arrow {{ transform: rotate(90deg); }}
.task-summary-body {{ display: none; padding: 0 16px 16px; }}
.task-summary-body.open {{ display: block; }}
.task-summary-body .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 8px; }}
.task-summary-body .metric {{ background: #16213e; padding: 8px 12px; border-radius: 4px; }}
.task-summary-body .metric .val {{ font-size: 16px; font-weight: bold; color: #e94560; }}
.task-summary-body .metric .label {{ font-size: 11px; color: #888; }}
.task-summary-body .tools-used {{ margin-top: 8px; font-size: 12px; color: #aaa; }}
.task-summary-body .tools-used span {{ display: inline-block; background: #0f3460; padding: 2px 8px; border-radius: 3px; margin: 2px; }}

/* Canvas area for charts */
.chart-canvas {{ width: 100%; height: 250px; }}

/* Legend */
.legend {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 12px 0; }}
.legend-item {{ display: flex; align-items: center; gap: 4px; font-size: 12px; }}
.legend-item .dot {{ width: 12px; height: 12px; border-radius: 2px; }}

/* Filter controls */
.controls {{ display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; align-items: center; }}
.controls label {{ font-size: 12px; color: #aaa; display: flex; align-items: center; gap: 4px; }}
.controls input[type="checkbox"] {{ accent-color: #e94560; }}

/* Title */
h1 {{ font-size: 24px; color: #e94560; margin-bottom: 4px; }}
.subtitle {{ font-size: 13px; color: #666; margin-bottom: 20px; }}

/* Scrollbar */
::-webkit-scrollbar {{ height: 8px; }}
::-webkit-scrollbar-track {{ background: #1a1a2e; }}
::-webkit-scrollbar-thumb {{ background: #333; border-radius: 4px; }}
</style>
</head>
<body>
<div class="container">
<h1>PinchBench Trace Dashboard</h1>
<div class="subtitle">Run {run_id} | Model: {model} | Generated: __TIMESTAMP__</div>

<!-- Summary Bar -->
<div class="summary-bar" id="summaryBar"></div>

<!-- Charts Row 1: Pie charts -->
<div class="charts-row">
  <div class="chart-container">
    <h3>LLM Calls Time vs Tool Calls Time</h3>
    <canvas id="pie1" height="250"></canvas>
  </div>
  <div class="chart-container">
    <h3>Prefill vs Decode vs Tool Time</h3>
    <canvas id="pie2" height="250"></canvas>
  </div>
  <div class="chart-container">
    <h3>Tool Breakdown (Top 4 + Other)</h3>
    <canvas id="pie3" height="250"></canvas>
  </div>
</div>

<!-- Cache Hit Rate Timeline -->
<div class="section">
  <h2>Average Cache Hit Rate Timeline (5s sampling)</h2>
  <canvas id="cacheTimeline" class="chart-canvas" height="200"></canvas>
</div>

<!-- Per-Task Cache Hit + Input Tokens -->
<div class="section">
  <h2>Per-Task Cache Hit Rate & Input Tokens</h2>
  <div class="controls" id="taskFilters"></div>
  <canvas id="perTaskChart" class="chart-canvas" height="300"></canvas>
</div>

<!-- Gantt Chart -->
<div class="section">
  <h2>Execution Timeline</h2>
  <div class="legend">
    <div class="legend-item"><div class="dot" style="background:{PREFILL_COLOR}"></div>Prefill (TTFT)</div>
    <div class="legend-item"><div class="dot" style="background:{DECODE_COLOR}"></div>Decode</div>
    <div class="legend-item"><div class="dot" style="background:#4caf50"></div>exec</div>
    <div class="legend-item"><div class="dot" style="background:#29b6f6"></div>read</div>
    <div class="legend-item"><div class="dot" style="background:#ff5722"></div>write</div>
    <div class="legend-item"><div class="dot" style="background:#e8eaf6;border:1px dashed #5c6bc0"></div>Sub-agent</div>
  </div>
  <div class="gantt-container" id="ganttChart"></div>
</div>

<!-- Task Summaries -->
<div class="section">
  <h2>Task Summaries</h2>
  <div id="taskSummaries"></div>
</div>
</div>

<div class="tooltip" id="tooltip" style="display:none"></div>

<script>
// ── Data ──
const GANTT_DATA = __GANTT_JSON__;
const GLOBAL = __GLOBAL_JSON__;
const CACHE_TIMELINE = __CACHE_TL_JSON__;
const PER_TASK = __PER_TASK_JSON__;

// ── Utility ──
const fmtMs = ms => ms < 1000 ? Math.round(ms) + 'ms' : (ms/1000).toFixed(1) + 's';
const fmtTok = n => n >= 1e6 ? (n/1e6).toFixed(1)+'M' : n >= 1e3 ? (n/1e3).toFixed(1)+'k' : String(n);
const TOOL_COLORS = __TOOL_COLORS_JSON__;
const UNKNOWN_TOOL_COLOR = '#{UNKNOWN_TOOL_COLOR}';
function toolColor(name) {{ return TOOL_COLORS[name] || UNKNOWN_TOOL_COLOR; }}

// ── Summary Bar ──
function renderSummaryBar() {{
  const g = GLOBAL;
  const items = [
    {{ value: g.total_tasks || 0, label: 'Total Tasks' }},
    {{ value: fmtMs(g.avg_execution_time_ms || 0), label: 'Avg Execution Time' }},
    {{ value: fmtMs(g.max_execution_time_ms || 0), label: 'Max Execution Time' }},
    {{ value: ((g.avg_cache_hit_rate || 0) * 100).toFixed(1) + '%', label: 'Avg Cache Hit Rate' }},
    {{ value: fmtTok(g.total_input_tokens || 0), label: 'Total Input Tokens' }},
    {{ value: fmtTok(g.total_output_tokens || 0), label: 'Total Output Tokens' }},
    {{ value: g.total_llm_calls || 0, label: 'Total LLM Calls' }},
    {{ value: g.total_tool_calls || 0, label: 'Total Tool Calls' }},
    {{ value: g.total_sub_agent_calls || 0, label: 'Agent Tool Calls' }},
    {{ value: fmtMs(g.avg_prefill_ms || 0), label: 'Avg Prefill' }},
    {{ value: fmtMs(g.avg_decode_ms || 0), label: 'Avg Decode' }},
    {{ value: fmtMs(g.avg_llm_call_ms || 0), label: 'Avg LLM Call' }},
  ];
  document.getElementById('summaryBar').innerHTML = items.map(i =>
    `<div class="stat-card"><div class="value">${{i.value}}</div><div class="label">${{i.label}}</div></div>`
  ).join('');
}}

// ── Simple Canvas Pie Chart ──
function drawPie(canvasId, data, colors) {{
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.offsetWidth * 2;
  const h = canvas.height = 500;
  ctx.scale(1, 1);

  const total = data.reduce((a, b) => a + b, 0);
  if (total === 0) {{
    ctx.fillStyle = '#333';
    ctx.font = '24px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('No data', w/2, h/2);
    return;
  }}

  const cx = w * 0.35, cy = h/2, r = Math.min(w*0.3, h*0.4);
  let startAngle = -Math.PI / 2;

  data.forEach((val, i) => {{
    const sliceAngle = (val / total) * 2 * Math.PI;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, startAngle, startAngle + sliceAngle);
    ctx.closePath();
    ctx.fillStyle = colors[i];
    ctx.fill();
    ctx.strokeStyle = '#1a1a2e';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Label
    if (val / total > 0.05) {{
      const midAngle = startAngle + sliceAngle / 2;
      const lx = cx + Math.cos(midAngle) * r * 0.65;
      const ly = cy + Math.sin(midAngle) * r * 0.65;
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 20px sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText((val/total*100).toFixed(1) + '%', lx, ly);
    }}
    startAngle += sliceAngle;
  }});

  // Legend
  const lx = w * 0.65;
  let ly = 40;
  data.forEach((val, i) => {{
    ctx.fillStyle = colors[i];
    ctx.fillRect(lx, ly, 20, 20);
    ctx.fillStyle = '#e0e0e0';
    ctx.font = '18px sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(`'${{data.length > 0 ? '' : ''}}'${{''}}  ${{val < 1000 ? val : fmtMs(val)}} (${{(val/total*100).toFixed(1)}}%)`, lx + 28, ly + 10);
    ly += 30;
  }});
}}

function fmtMs(v) {{ return v >= 1000 ? (v/1000).toFixed(1)+'s' : Math.round(v)+'ms'; }}

function renderPieCharts() {{
  const g = GLOBAL;
  const llmTime = g.total_llm_ms || 0;
  const toolTime = g.total_tool_ms || 0;

  // Pie 1: LLM vs Tool
  drawPie('pie1', [llmTime, toolTime], ['#1565c0', '#4caf50']);

  // Pie 2: Prefill vs Decode vs Tool
  const prefillTime = (g.avg_prefill_ms || 0) * (g.total_llm_calls || 1);
  const decodeTime = (g.avg_decode_ms || 0) * (g.total_llm_calls || 1);
  drawPie('pie2', [prefillTime, decodeTime, toolTime], ['#1565c0', '#42a5f5', '#4caf50']);

  // Pie 3: Tool breakdown
  const toolBreakdown = {{}};
  GANTT_DATA.forEach(task => {{
    task.events.forEach(ev => {{
      if (ev.type === 'tool_use') {{
        const name = ev.tool_name || 'unknown';
        toolBreakdown[name] = (toolBreakdown[name] || 0) + ev.duration_ms;
      }}
    }});
  }});
  const sorted = Object.entries(toolBreakdown).sort((a, b) => b[1] - a[1]);
  const top4 = sorted.slice(0, 4);
  const other = sorted.slice(4).reduce((s, [, v]) => s + v, 0);
  const p3Labels = top4.map(([n]) => n);
  const p3Values = top4.map(([, v]) => v);
  if (other > 0) {{ p3Labels.push('Other'); p3Values.push(other); }}
  const p3Colors = p3Labels.map(n => toolColor(n));
  drawPie('pie3', p3Values, p3Colors);
}}

// ── Cache Timeline ──
function drawCacheTimeline() {{
  const canvas = document.getElementById('cacheTimeline');
  if (!canvas || CACHE_TIMELINE.length === 0) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.offsetWidth * 2;
  const h = canvas.height = 400;

  const data = CACHE_TIMELINE;
  const maxRate = Math.max(...data.map(d => d.avg_cache_hit_rate), 0.01);
  const padding = {{ top: 30, right: 40, bottom: 50, left: 80 }};
  const plotW = w - padding.left - padding.right;
  const plotH = h - padding.top - padding.bottom;

  // Background
  ctx.fillStyle = '#0d1b2a';
  ctx.fillRect(0, 0, w, h);

  // Grid
  ctx.strokeStyle = '#1a2a3a';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {{
    const y = padding.top + (i / 5) * plotH;
    ctx.beginPath(); ctx.moveTo(padding.left, y); ctx.lineTo(w - padding.right, y); ctx.stroke();
    ctx.fillStyle = '#666'; ctx.font = '18px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText((maxRate * (1 - i/5) * 100).toFixed(0) + '%', padding.left - 8, y + 6);
  }}

  // X axis labels
  const maxElapsed = data[data.length - 1]?.elapsed_sec || 0;
  ctx.fillStyle = '#666'; ctx.font = '18px sans-serif'; ctx.textAlign = 'center';
  const xStep = Math.ceil(data.length / 10);
  data.forEach((d, i) => {{
    if (i % xStep === 0 || i === data.length - 1) {{
      const x = padding.left + (d.elapsed_sec / maxElapsed) * plotW;
      ctx.fillText(d.elapsed_sec.toFixed(0) + 's', x, h - 10);
    }}
  }});

  // Line
  ctx.beginPath();
  ctx.strokeStyle = '#e94560';
  ctx.lineWidth = 3;
  data.forEach((d, i) => {{
    const x = padding.left + (d.elapsed_sec / maxElapsed) * plotW;
    const y = padding.top + (1 - d.avg_cache_hit_rate / maxRate) * plotH;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }});
  ctx.stroke();

  // Fill under
  const lastX = padding.left + plotW;
  ctx.lineTo(lastX, padding.top + plotH);
  ctx.lineTo(padding.left, padding.top + plotH);
  ctx.closePath();
  ctx.fillStyle = 'rgba(233, 69, 96, 0.1)';
  ctx.fill();

  // Label
  ctx.fillStyle = '#e94560'; ctx.font = 'bold 20px sans-serif'; ctx.textAlign = 'left';
  ctx.fillText('Avg Cache Hit Rate', padding.left + 10, padding.top + 20);
}}

// ── Per-Task Chart ──
let perTaskVisible = {{}};
function drawPerTaskChart() {{
  const canvas = document.getElementById('perTaskChart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.offsetWidth * 2;
  const h = canvas.height = 600;
  const padding = {{ top: 30, right: 80, bottom: 80, left: 80 }};
  const plotW = w - padding.left - padding.right;
  const plotH = h - padding.top - padding.bottom;

  ctx.fillStyle = '#0d1b2a';
  ctx.fillRect(0, 0, w, h);

  const tasks = PER_TASK.filter(s => perTaskVisible[s.task_id] !== false);
  if (tasks.length === 0) {{
    ctx.fillStyle = '#666'; ctx.font = '24px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('No tasks selected', w/2, h/2);
    return;
  }}

  const barW = Math.min(60, (plotW / tasks.length) * 0.6);
  const gap = (plotW - barW * tasks.length) / (tasks.length + 1);

  // Y axis (cache hit rate %)
  ctx.strokeStyle = '#1a2a3a'; ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {{
    const y = padding.top + (i / 5) * plotH;
    ctx.beginPath(); ctx.moveTo(padding.left, y); ctx.lineTo(w - padding.right, y); ctx.stroke();
    ctx.fillStyle = '#666'; ctx.font = '18px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText((100 - i * 20) + '%', padding.left - 8, y + 6);
  }}

  // Bars
  tasks.forEach((t, i) => {{
    const x = padding.left + gap + i * (barW + gap);
    const rate = t.avg_cache_hit_rate || 0;
    const barH = rate * plotH;
    const y = padding.top + plotH - barH;

    ctx.fillStyle = '#1565c0';
    ctx.fillRect(x, y, barW, barH);

    // Score dot
    ctx.beginPath();
    ctx.arc(x + barW/2, padding.top + plotH * (1 - (t.score || 0)), 6, 0, Math.PI * 2);
    ctx.fillStyle = '#e94560';
    ctx.fill();

    // Label
    ctx.save();
    ctx.translate(x + barW/2, h - 10);
    ctx.rotate(-Math.PI / 4);
    ctx.fillStyle = '#aaa'; ctx.font = '16px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText(t.task_id, 0, 0);
    ctx.restore();
  }});

  // Legend
  ctx.fillStyle = '#1565c0'; ctx.fillRect(w - padding.right + 10, padding.top, 16, 16);
  ctx.fillStyle = '#aaa'; ctx.font = '16px sans-serif'; ctx.textAlign = 'left';
  ctx.fillText('Cache Hit Rate', w - padding.right + 32, padding.top + 14);
  ctx.fillStyle = '#e94560';
  ctx.beginPath(); ctx.arc(w - padding.right + 18, padding.top + 40, 6, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#aaa';
  ctx.fillText('Score', w - padding.right + 32, padding.top + 45);
}}

function renderTaskFilters() {{
  const container = document.getElementById('taskFilters');
  PER_TASK.forEach(t => {{
    perTaskVisible[t.task_id] = true;
    const label = document.createElement('label');
    label.innerHTML = `<input type="checkbox" checked data-task="${{t.task_id}}"> ${{t.task_id}}`;
    label.querySelector('input').addEventListener('change', (e) => {{
      perTaskVisible[e.target.dataset.task] = e.target.checked;
      drawPerTaskChart();
    }});
    container.appendChild(label);
  }});
}}

// ── Gantt Chart ──
function renderGantt() {{
  const container = document.getElementById('ganttChart');
  const maxDur = Math.max(...GANTT_DATA.map(t => t.duration_sec), 1);
  const pxPerSec = Math.min(800 / maxDur, 200); // scale

  let html = '';
  GANTT_DATA.forEach(task => {{
    const score = task.score || 0;
    const scoreClass = score >= 0.8 ? 'high' : score >= 0.4 ? 'mid' : 'low';
    const scorePct = (score * 100).toFixed(0);

    html += `<div class="gantt-task">`;
    html += `<div class="gantt-header">
      <span class="task-name">${{task.task_id}}</span>
      <span class="score ${{scoreClass}}">${{scorePct}}%</span>
      <span class="duration">${{task.duration_sec.toFixed(1)}}s</span>
    </div>`;

    // Group events by row
    const rows = {{}};
    task.events.forEach(ev => {{
      const row = ev.row || 0;
      if (!rows[row]) rows[row] = [];
      rows[row].push(ev);
    }});

    // Render sub-agent label if applicable
    const hasSubAgent = task.events.some(e => e.agent_type && e.agent_type.startsWith('sub-agent'));
    if (hasSubAgent) {{
      html += `<div class="sub-agent-label">└─ Sub-agent execution</div>`;
    }}

    const maxRow = Math.max(...Object.keys(rows).map(Number), 0);
    for (let r = 0; r <= maxRow; r++) {{
      const rowEvents = rows[r] || [];
      html += `<div class="gantt-row" style="margin-left:220px">`;
      rowEvents.forEach(ev => {{
        const left = ev.offset_sec * pxPerSec;
        const width = Math.max((ev.duration_ms / 1000) * pxPerSec, 2);

        if (ev.type === 'llm_call') {{
          // Split prefill and decode
          const ttftWidth = Math.max((ev.ttft_ms / 1000) * pxPerSec, 1);
          const decodeWidth = Math.max((ev.decode_ms / 1000) * pxPerSec, 1);
          html += `<div class="gantt-bar prefill" style="left:${{left}}px;width:${{ttftWidth}}px"
            data-info='${{JSON.stringify(ev).replace(/'/g, "&#39;")}}'></div>`;
          if (ev.decode_ms > 0) {{
            html += `<div class="gantt-bar decode" style="left:${{left + ttftWidth}}px;width:${{decodeWidth}}px"
              data-info='${{JSON.stringify(ev).replace(/'/g, "&#39;")}}'></div>`;
          }}
        }} else if (ev.type === 'tool_use') {{
          const isSub = ev.agent_type && ev.agent_type.startsWith('sub-agent');
          html += `<div class="gantt-bar tool" style="left:${{left}}px;width:${{width}}px;--tool-color:${{toolColor(ev.tool_name)}};${{isSub ? 'background:'+SUB_AGENT_BG+';' : ''}}"
            data-info='${{JSON.stringify(ev).replace(/'/g, "&#39;")}}'></div>`;
        }}
      }});
      html += `</div>`;
    }}

    // Scale
    html += `<div class="gantt-scale">`;
    const step = maxDur <= 10 ? 1 : maxDur <= 60 ? 5 : maxDur <= 300 ? 15 : 30;
    for (let s = 0; s <= maxDur; s += step) {{
      html += `<span style="width:${{step * pxPerSec}}px">${{s}}s</span>`;
    }}
    html += `</div>`;

    html += `</div>`;
  }});

  container.innerHTML = html;

  // Tooltip
  const tooltip = document.getElementById('tooltip');
  container.querySelectorAll('.gantt-bar').forEach(bar => {{
    bar.addEventListener('mouseenter', (e) => {{
      const info = JSON.parse(bar.dataset.info);
      let content = `<div class="title">${{info.type === 'llm_call' ? 'LLM Call' : 'Tool: ' + (info.tool_name || '')}}</div>`;
      content += `<div class="row"><span class="label">Duration</span><span class="val">${{fmtMs(info.total_ms || info.duration_ms || 0)}}</span></div>`;
      if (info.type === 'llm_call') {{
        content += `<div class="row"><span class="label">TTFT</span><span class="val">${{fmtMs(info.ttft_ms || 0)}}</span></div>`;
        content += `<div class="row"><span class="label">Decode</span><span class="val">${{fmtMs(info.decode_ms || 0)}}</span></div>`;
        content += `<div class="row"><span class="label">Input/Output</span><span class="val">${{fmtTok(info.input_tokens)}} / ${{fmtTok(info.output_tokens)}}</span></div>`;
        content += `<div class="row"><span class="label">Cache Hit</span><span class="val">${{(info.cache_hit_rate * 100).toFixed(1)}}%</span></div>`;
      }}
      if (info.tool_input) {{
        content += `<div class="row"><span class="label">Input</span><span class="val">${{JSON.stringify(info.tool_input).slice(0, 100)}}</span></div>`;
      }}
      if (info.tool_output) {{
        content += `<div class="row"><span class="label">Output</span><span class="val">${{info.tool_output.slice(0, 100)}}</span></div>`;
      }}
      tooltip.innerHTML = content;
      tooltip.style.display = 'block';
    }});
    bar.addEventListener('mousemove', (e) => {{
      tooltip.style.left = (e.clientX + 15) + 'px';
      tooltip.style.top = (e.clientY + 15) + 'px';
    }});
    bar.addEventListener('mouseleave', () => {{
      tooltip.style.display = 'none';
    }});
  }});
}}

// ── Task Summaries ──
function renderTaskSummaries() {{
  const container = document.getElementById('taskSummaries');
  let html = '';
  PER_TASK.forEach(t => {{
    const score = t.score || 0;
    const scorePct = (score * 100).toFixed(0);
    const scoreClass = score >= 0.8 ? 'high' : score >= 0.4 ? 'mid' : 'low';
    const totalSec = ((t.total_time_ms || 0) / 1000).toFixed(1);

    html += `<div class="task-summary">
      <div class="task-summary-header" onclick="this.classList.toggle('open');this.nextElementSibling.classList.toggle('open')">
        <span class="arrow">&#9654;</span>
        <span class="task-name" style="font-weight:600;font-size:13px;min-width:220px">${{t.task_id}}</span>
        <span class="score ${{scoreClass}}" style="font-size:12px;padding:2px 8px;border-radius:4px">${{scorePct}}%</span>
        <span style="font-size:12px;color:#888">${{totalSec}}s</span>
        <span style="font-size:12px;color:#888">${{t.llm_call_count}} LLM / ${{t.tool_call_count}} tools</span>
      </div>
      <div class="task-summary-body">
        <div class="metrics">
          <div class="metric"><div class="val">${{(t.total_llm_ms/1000).toFixed(1)}}s</div><div class="label">LLM Time</div></div>
          <div class="metric"><div class="val">${{(t.total_tool_ms/1000).toFixed(1)}}s</div><div class="label">Tool Time</div></div>
          <div class="metric"><div class="val">${{t.avg_ttft_ms.toFixed(0)}}ms</div><div class="label">Avg TTFT</div></div>
          <div class="metric"><div class="val">${{t.avg_decode_ms.toFixed(0)}}ms</div><div class="label">Avg Decode</div></div>
          <div class="metric"><div class="val">${{(t.avg_cache_hit_rate*100).toFixed(1)}}%</div><div class="label">Avg Cache Hit</div></div>
          <div class="metric"><div class="val">${{(t.min_cache_hit_rate*100).toFixed(0)}}% - ${{(t.max_cache_hit_rate*100).toFixed(0)}}%</div><div class="label">Cache Range</div></div>
          <div class="metric"><div class="val">${{fmtTok(t.total_input_tokens)}}</div><div class="label">Input Tokens</div></div>
          <div class="metric"><div class="val">${{fmtTok(t.total_output_tokens)}}</div><div class="label">Output Tokens</div></div>
        </div>
        <div class="tools-used">Tools: ${{(t.tools_used || []).map(n => `<span>${{n}}</span>`).join(' ')}}</div>
        ${{t.tool_call_errors ? `<div class="tools-used" style="color:#e94560">Errors: ${{t.tool_call_errors}}</div>` : ''}}
      </div>
    </div>`;
  }});
  container.innerHTML = html;
}}

// ── Init ──
renderSummaryBar();
renderPieCharts();
renderTaskFilters();
drawCacheTimeline();
drawPerTaskChart();
renderGantt();
renderTaskSummaries();
</script>
</body>
</html>"""

    # Replace placeholders
    html = html.replace("__GANTT_JSON__", gantt_json)
    html = html.replace("__GLOBAL_JSON__", global_json)
    html = html.replace("__CACHE_TL_JSON__", cache_tl_json)
    html = html.replace("__PER_TASK_JSON__", per_task_json)
    html = html.replace("__TOOL_COLORS_JSON__", json.dumps(TOOL_COLORS))
    html = html.replace("__TIMESTAMP__", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    html = html.replace("#{UNKNOWN_TOOL_COLOR}", UNKNOWN_TOOL_COLOR)

    return html


def main():
    parser = argparse.ArgumentParser(description="Generate PinchBench trace dashboard")
    parser.add_argument("--results-dir", default="results", help="Results directory")
    parser.add_argument("--run-id", help="Run ID (auto-detect if not specified)")
    parser.add_argument("--model", default="gpt-oss-120b", help="Model name slug")
    parser.add_argument("--output", default=None, help="Output HTML file")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    # Auto-detect run_id
    run_id = args.run_id
    model = args.model
    if not run_id:
        json_files = list(results_dir.glob(f"*_*.json"))
        if json_files:
            json_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
            fname = json_files[0].stem
            run_id = fname.split("_")[0]
            model = "_".join(fname.split("_")[1:])
            print(f"Auto-detected: run_id={run_id}, model={model}")
        else:
            print("ERROR: No result JSON found. Specify --run-id.")
            sys.exit(1)

    output = args.output or results_dir.parent / "trace_dashboard.html"

    # Load data (merge_traces.py should have been run first)
    events, summary = load_data(results_dir, run_id, model)

    if not events:
        # Try running merge_traces.py first
        print("No merged trace found, running merge_traces.py...")
        import subprocess
        result = subprocess.run(
            [sys.executable, "scripts/merge_traces.py", "--results-dir", str(results_dir), "--run-id", run_id, "--model", model],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print(result.stderr)
            print("ERROR: merge_traces.py failed. Run it manually first.")
            sys.exit(1)
        events, summary = load_data(results_dir, run_id, model)

    if not events:
        print("No trace events found. Run benchmark with trace extraction first.")
        sys.exit(0)

    print(f"Generating dashboard for run {run_id}...")
    print(f"  Events: {len(events)}, Tasks: {len(summary.get('per_task', []))}")

    html = generate_html(events, summary, run_id, model)

    output = Path(output)
    output.write_text(html, encoding="utf-8")
    print(f"Dashboard saved to: {output}")


if __name__ == "__main__":
    main()
