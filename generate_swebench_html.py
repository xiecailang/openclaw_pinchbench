#!/usr/bin/env python3
"""Generate an interactive HTML visualization for SWE-bench Pro results.

Usage:
    python3 generate_swebench_html.py [--results-dir DIR] [--output FILE]
"""

import argparse
import json
import os
import glob
import html as html_mod
import re
from datetime import datetime
from collections import defaultdict


def fmt_duration(seconds):
    if seconds < 0:
        return "0s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def fmt_ts(iso_str):
    from datetime import datetime
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%H:%M:%S")
    except Exception:
        return iso_str


def parse_iso_ts(iso_str):
    from datetime import datetime
    try:
        return datetime.fromisoformat(iso_str.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0


# ── Data loading ───────────────────────────────────────────────────────────
def load_results(results_dir):
    """Load all instance_*.json files."""
    results = []
    for f in sorted(glob.glob(os.path.join(results_dir, "instance_*.json"))):
        try:
            d = json.load(open(f))
            results.append(d)
        except Exception:
            pass
    return results


def load_summary(results_dir):
    """Load summary.json if it exists."""
    path = os.path.join(results_dir, "summary.json")
    if os.path.exists(path):
        return json.load(open(path))
    return None


def load_swebench_tasks():
    """Load original task metadata from SWE-bench Pro dataset."""
    try:
        import os
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from datasets import load_dataset
        ds = load_dataset("ScaleAI/SWE-bench_Pro", split="test", token=True)
        tasks = {}
        for t in ds:
            tasks[t["instance_id"]] = {
                "problem_statement": t.get("problem_statement", ""),
                "patch": t.get("patch", ""),
                "base_commit": t.get("base_commit", ""),
            }
        return tasks
    except Exception:
        return {}


# ── HTML Generation ────────────────────────────────────────────────────────
def generate_html(results, summary, swebench_tasks, output_path):
    """Generate the full HTML file."""

    # Sort results
    results_with_changes = [r for r in results if r.get("has_changes", False)]
    results_no_changes = [r for r in results if not r.get("has_changes", False)]

    # Stats
    total = len(results)
    with_changes = len(results_with_changes)
    no_changes = len(results_no_changes)
    total_time = sum(r.get("task_duration_seconds", 0) for r in results)
    total_steps = sum(r.get("num_steps", 0) for r in results)
    avg_time = total_time / total if total > 0 else 0

    # Repo breakdown
    repo_stats = defaultdict(lambda: {"total": 0, "changes": 0})
    for r in results:
        repo = r.get("repo", "unknown")
        repo_stats[repo]["total"] += 1
        if r.get("has_changes", False):
            repo_stats[repo]["changes"] += 1

    # Step type analysis
    step_types = defaultdict(int)
    for r in results:
        for s in r.get("steps", []):
            action = s.get("action", "").lower()
            cmd = s.get("command", "")
            out = s.get("output_preview", "")
            if cmd:
                if any(k in cmd.lower() for k in ["sed -i", "python3 -c", "cat >"]):
                    step_types["edit"] += 1
                elif any(k in cmd.lower() for k in ["grep", "find", "ls", "cat ", "head", "tail", "sed -n"]):
                    step_types["read"] += 1
                elif any(k in cmd.lower() for k in ["pytest", "python3 ", "make", "npm test"]):
                    step_types["test"] += 1
                else:
                    step_types["other"] += 1
            elif out:
                step_types["output"] += 1
            else:
                step_types["llm"] += 1

    model_name = summary.get("model", "gpt-oss-120b") if summary else "gpt-oss-120b"

    # Build per-task timeline data
    timeline_data = []
    for r in results:
        steps = r.get("steps", [])
        cursor = 0
        bars = []
        for s in steps:
            dur = s.get("duration", 0)
            action = s.get("action", "")
            cmd = s.get("command", "")
            is_submit = s.get("is_submit", False) or "echo COMPLETE" in (cmd or "")

            if cmd and dur > 0:
                bar_type = "cmd"
                if any(k in cmd.lower() for k in ["sed -i", "python3 -c", "cat >", "cat >>"]):
                    bar_type = "edit"
                elif any(k in cmd.lower() for k in ["pytest", "python3 "]) and "sed" not in cmd.lower():
                    bar_type = "test"
                elif any(k in cmd.lower() for k in ["grep", "find", "head", "tail"]):
                    bar_type = "read"

                bars.append({
                    "start": cursor,
                    "duration": dur,
                    "type": bar_type,
                    "label": cmd[:80],
                    "action": action[:100],
                    "output": s.get("output_preview", "")[:500],
                    "submit": is_submit,
                })
            elif not cmd and dur > 0:
                bars.append({
                    "start": cursor,
                    "duration": dur,
                    "type": "llm",
                    "label": action[:100],
                    "action": action[:100],
                    "output": "",
                    "submit": False,
                })
            cursor += dur

        timeline_data.append({
            "instance_id": r["instance_id"],
            "repo": r.get("repo", ""),
            "has_changes": r.get("has_changes", False),
            "num_steps": r.get("num_steps", 0),
            "task_duration": r.get("task_duration_seconds", 0),
            "bars": bars,
            "patch_preview": r.get("patch_preview", ""),
            "problem_statement": "",
        })

    # Enrich with original problem statements
    for td in timeline_data:
        if td["instance_id"] in swebench_tasks:
            td["problem_statement"] = swebench_tasks[td["instance_id"]]["problem_statement"]

    # ── CSS ─────────────────────────────────────────────────────────────────
    css = """
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#0a0a1a; color:#e0e0f0; font-family:'SF Mono',Monaco,Consolas,'Courier New',monospace; font-size:13px; }
h1, h2, h3 { color:#fff; font-weight:600; }
a { color:#64b5f6; text-decoration:none; }
a:hover { text-decoration:underline; }

/* Header */
.header { padding:24px 32px; border-bottom:1px solid #2a2a4a; background:#0d0d24; }
.header h1 { font-size:22px; margin-bottom:4px; }
.header .subtitle { color:#888; font-size:13px; }

/* Stats cards */
.stats { display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:16px; padding:20px 32px; }
.stat-card { background:#12122a; border:1px solid #2a2a4a; border-radius:8px; padding:16px 20px; }
.stat-card .label { color:#888; font-size:11px; text-transform:uppercase; letter-spacing:1px; }
.stat-card .value { color:#fff; font-size:24px; font-weight:700; margin-top:4px; }
.stat-card .value.green { color:#4caf50; }
.stat-card .value.amber { color:#ff9800; }
.stat-card .value.red { color:#f44336; }
.stat-card .value.blue { color:#2196f3; }

/* Repo table */
.section { padding:16px 32px; }
.section-title { font-size:16px; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #2a2a4a; }

table { width:100%; border-collapse:collapse; }
th { text-align:left; padding:8px 12px; border-bottom:2px solid #2a2a4a; color:#888; font-size:11px; text-transform:uppercase; }
td { padding:8px 12px; border-bottom:1px solid #1a1a3a; vertical-align:top; }
tr:hover td { background:#1a1a3a; }
.badge { display:inline-block; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600; }
.badge-green { background:#1b5e20; color:#4caf50; }
.badge-red { background:#4a1010; color:#f44336; }

/* Timeline */
.task-section { margin:16px 32px; background:#0d0d24; border:1px solid #2a2a4a; border-radius:8px; overflow:hidden; }
.task-header { display:flex; align-items:center; padding:12px 16px; cursor:pointer; border-bottom:1px solid #1a1a3a; }
.task-header:hover { background:#1a1a3a; }
.task-header h3 { font-size:14px; margin:0; flex:1; }
.task-meta { display:flex; gap:16px; font-size:12px; color:#888; }
.task-meta span { white-space:nowrap; }
.task-body { display:none; padding:0; }
.task-body.open { display:block; }

/* Gantt-style bars */
.timeline-container { position:relative; padding:12px 16px; overflow-x:auto; }
.timeline-ruler { display:flex; border-bottom:1px solid #333; padding-bottom:4px; margin-bottom:8px; }
.ruler-tick { font-size:10px; color:#666; white-space:nowrap; min-width:60px; }
.timeline-bar-row { position:relative; height:28px; margin-bottom:2px; }
.timeline-bar { position:absolute; height:24px; border-radius:3px; cursor:pointer; transition:opacity 0.15s; }
.timeline-bar:hover { opacity:0.85; z-index:10; }
.bar-llm { background:#1565c0; }
.bar-cmd { background:#37474f; }
.bar-read { background:#29b6f6; }
.bar-edit { background:#4caf50; }
.bar-test { background:#ff9800; }

/* Tooltip */
.tooltip { position:fixed; background:#1a1a3a; border:1px solid #3a3a5a; border-radius:6px; padding:10px 14px; font-size:12px; max-width:500px; z-index:1000; pointer-events:none; display:none; box-shadow:0 4px 16px rgba(0,0,0,0.5); }
.tooltip.show { display:block; }
.tooltip .tip-label { color:#64b5f6; font-weight:600; margin-bottom:4px; }
.tooltip .tip-detail { color:#aaa; white-space:pre-wrap; max-height:200px; overflow-y:auto; font-size:11px; }

/* Steps table */
.steps-table { width:100%; }
.steps-table td { font-size:12px; padding:4px 8px; }
.steps-table .step-num { color:#666; width:40px; }
.steps-table .step-action { max-width:300px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.steps-table .step-cmd { font-size:11px; color:#90a4ae; max-width:400px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.steps-table .step-dur { color:#888; text-align:right; width:80px; }

/* Patch */
.patch-section { padding:12px 16px; border-top:1px solid #2a2a4a; }
.patch-section h4 { color:#4caf50; margin-bottom:8px; }
.patch-code { background:#0a0a1a; border:1px solid #1a1a3a; border-radius:4px; padding:12px; font-size:11px; overflow-x:auto; white-space:pre; color:#e0e0f0; max-height:400px; overflow-y:auto; }
.patch-code .add-line { color:#4caf50; }
.patch-code .del-line { color:#f44336; }

/* Problem statement */
.problem-section { padding:12px 16px; border-top:1px solid #2a2a4a; }
.problem-section h4 { color:#ff9800; margin-bottom:8px; }
.problem-text { background:#0a0a1a; border:1px solid #1a1a3a; border-radius:4px; padding:12px; font-size:12px; max-height:300px; overflow-y:auto; white-space:pre-wrap; color:#ccc; }

/* Legend */
.legend { display:flex; gap:16px; padding:8px 32px; font-size:12px; color:#888; }
.legend-item { display:flex; align-items:center; gap:6px; }
.legend-dot { width:12px; height:12px; border-radius:3px; }

/* Filters */
.filters { display:flex; gap:8px; padding:12px 32px; align-items:center; }
.filter-btn { padding:4px 12px; border-radius:4px; border:1px solid #3a3a5a; background:transparent; color:#ccc; cursor:pointer; font-size:12px; }
.filter-btn:hover, .filter-btn.active { background:#2a2a4a; color:#fff; }
.filter-btn.active-green { border-color:#4caf50; color:#4caf50; }
.filter-btn.active-red { border-color:#f44336; color:#f44336; }
.search-input { background:#12122a; border:1px solid #3a3a5a; border-radius:4px; padding:6px 12px; color:#e0e0f0; font-size:12px; width:300px; }
.search-input:focus { outline:none; border-color:#64b5f6; }

/* Sort buttons */
.sort-btn { cursor:pointer; user-select:none; }
.sort-btn:hover { color:#fff; }
</style>
"""

    # ── JavaScript ──────────────────────────────────────────────────────────
    js = """
<script>
function toggleTask(el) {
    const body = el.closest('.task-section').querySelector('.task-body');
    body.classList.toggle('open');
}

function showTooltip(e, label, detail) {
    const tip = document.getElementById('tooltip');
    tip.querySelector('.tip-label').textContent = label;
    tip.querySelector('.tip-detail').textContent = detail;
    tip.classList.add('show');
    let x = e.clientX + 12, y = e.clientY + 12;
    if (x + 500 > window.innerWidth) x = e.clientX - 510;
    if (y + 200 > window.innerHeight) y = e.clientY - 200;
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
}

function hideTooltip() {
    document.getElementById('tooltip').classList.remove('show');
}

function filterTasks(type) {
    const sections = document.querySelectorAll('.task-section');
    const btns = document.querySelectorAll('.filter-btn');
    btns.forEach(b => { b.classList.remove('active', 'active-green', 'active-red'); });
    event.target.classList.add('active', type === 'all' ? '' : (type === 'changes' ? 'active-green' : 'active-red'));

    sections.forEach(s => {
        const hasChanges = s.dataset.hasChanges === 'true';
        if (type === 'all' || (type === 'changes' && hasChanges) || (type === 'no-changes' && !hasChanges)) {
            s.style.display = '';
        } else {
            s.style.display = 'none';
        }
    });
}

function searchTasks(query) {
    const sections = document.querySelectorAll('.task-section');
    const q = query.toLowerCase();
    sections.forEach(s => {
        const text = s.textContent.toLowerCase();
        s.style.display = text.includes(q) ? '' : 'none';
    });
}

function sortTasks(by) {
    const container = document.getElementById('task-list');
    const sections = Array.from(container.querySelectorAll('.task-section'));
    sections.sort((a, b) => {
        const va = a.dataset[by] || 0;
        const vb = b.dataset[by] || 0;
        return parseFloat(vb) - parseFloat(va);
    });
    sections.forEach(s => container.appendChild(s));
}
</script>
"""

    # ── Build timeline bars HTML ────────────────────────────────────────────
    def build_timeline_bars(bars, total_duration):
        if not bars or total_duration == 0:
            return ""
        bars_html = []
        for b in bars:
            pct_start = (b["start"] / total_duration) * 100
            pct_width = max((b["duration"] / total_duration) * 100, 0.3)
            bar_class = f'bar-{b["type"]}'
            label = b.get("label", "")[:60]
            tip_label = b.get("label", "")[:200]
            tip_detail = ""
            if b.get("action"):
                tip_detail += f"Action: {b['action']}\n"
            if b.get("output"):
                tip_detail += f"Output: {b['output'][:300]}"
            tip_detail_escaped = html_mod.escape(tip_detail)
            label_escaped = html_mod.escape(label)
            bars_html.append(
                f'<div class="timeline-bar {bar_class}" '
                f'style="left:{pct_start:.2f}%;width:{pct_width:.2f}%;" '
                f'onmouseenter="showTooltip(event,\'{label_escaped}\',\'{tip_detail_escaped}\')" '
                f'onmouseleave="hideTooltip()" '
                f'title="{label_escaped}"></div>'
            )
        return "".join(bars_html)

    def build_steps_table(steps):
        rows = []
        for s in steps:
            num = s.get("step", "?")
            action = html_mod.escape(s.get("action", "")[:100])
            cmd = html_mod.escape(s.get("command", "")[:200])
            out = html_mod.escape(s.get("output_preview", "")[:200])
            dur = fmt_duration(s.get("duration", 0))
            tip = ""
            if cmd:
                tip = cmd
            if out:
                tip += "\n" + out if tip else out
            tip_escaped = html_mod.escape(tip)
            rows.append(
                f'<tr>'
                f'<td class="step-num">{num}</td>'
                f'<td class="step-action" title="{tip_escaped}">{action}</td>'
                f'<td class="step-cmd">{cmd}</td>'
                f'<td class="step-dur">{dur}</td>'
                f'</tr>'
            )
        return "".join(rows)

    def build_patch_html(patch):
        if not patch:
            return ""
        lines = patch.split("\n")
        colored_lines = []
        for line in lines:
            escaped = html_mod.escape(line)
            if line.startswith("+") and not line.startswith("+++"):
                colored_lines.append(f'<span class="add-line">{escaped}</span>')
            elif line.startswith("-") and not line.startswith("---"):
                colored_lines.append(f'<span class="del-line">{escaped}</span>')
            else:
                colored_lines.append(escaped)
        return "\n".join(colored_lines)

    # ── Build task sections ─────────────────────────────────────────────────
    task_html_parts = []
    for td in timeline_data:
        iid_short = td["instance_id"].split("__")[-1][:50]
        repo = td["repo"]
        dur = td["task_duration"]
        steps = td["num_steps"]
        has_chg = td["has_changes"]
        patch = td.get("patch_preview", "")
        problem = td.get("problem_statement", "")

        status_badge = '<span class="badge badge-green">Has Changes</span>' if has_chg else '<span class="badge badge-red">No Changes</span>'

        timeline_bars = build_timeline_bars(td["bars"], dur)
        steps_table = build_steps_table(
            json.load(open(os.path.join(results_dir, f"{td['instance_id']}.json"))).get("steps", [])
        )
        patch_html = build_patch_html(patch)
        problem_escaped = html_mod.escape(problem[:2000])

        bars_per_row = ""
        if timeline_bars:
            ticks = ""
            tick_interval = max(dur / 10, 1)
            for i in range(11):
                val = tick_interval * i
                ticks += f'<span class="ruler-tick" style="min-width:{100/10:.1f}%">{fmt_duration(val)}</span>'
            bars_per_row = f"""
            <div class="timeline-ruler">{ticks}</div>
            <div class="timeline-bar-row">{timeline_bars}</div>
            """

        section = f"""
<div class="task-section" data-has-changes="{str(has_chg).lower()}" data-duration="{dur}" data-steps="{steps}">
  <div class="task-header" onclick="toggleTask(this)">
    <h3><span class="badge {'badge-green' if has_chg else 'badge-red'}">{'+' if has_chg else '-'}</span> {iid_short}</h3>
    <div class="task-meta">
      <span>{repo}</span>
      <span>{steps} steps</span>
      <span>{fmt_duration(dur)}</span>
      {status_badge}
    </div>
  </div>
  <div class="task-body">
    {f'<div class="problem-section"><h4>Problem Statement</h4><div class="problem-text">{problem_escaped}</div></div>' if problem else ''}
    <div class="timeline-container">{bars_per_row}</div>
    <table class="steps-table"><tbody>{steps_table}</tbody></table>
    {f'<div class="patch-section"><h4>Patch ({len(patch)} bytes)</h4><div class="patch-code">{patch_html}</div></div>' if patch_html else ''}
  </div>
</div>
"""
        task_html_parts.append(section)

    # ── Repo table ──────────────────────────────────────────────────────────
    repo_rows = []
    for repo, stats in sorted(repo_stats.items(), key=lambda x: -x[1]["total"]):
        pct = stats["changes"] / stats["total"] * 100 if stats["total"] > 0 else 0
        repo_rows.append(
            f'<tr>'
            f'<td>{repo}</td>'
            f'<td>{stats["total"]}</td>'
            f'<td><span class="badge badge-green">{stats["changes"]}</span></td>'
            f'<td>{pct:.0f}%</td>'
            f'</tr>'
        )

    # ── Assemble HTML ──────────────────────────────────────────────────────
    all_tasks_html = "".join(task_html_parts)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SWE-bench Pro — {html_mod.escape(model_name)}</title>
{css}
</head>
<body>

<div class="header">
  <h1>SWE-bench Pro — {html_mod.escape(model_name)}</h1>
  <div class="subtitle">gpt-oss-120b on vLLM (DGX Spark) • {total} tasks • {datetime.now().strftime("%Y-%m-%d %H:%M")}</div>
</div>

<div class="stats">
  <div class="stat-card">
    <div class="label">Total Tasks</div>
    <div class="value blue">{total}</div>
  </div>
  <div class="stat-card">
    <div class="label">With Code Changes</div>
    <div class="value green">{with_changes}</div>
  </div>
  <div class="stat-card">
    <div class="label">No Changes</div>
    <div class="value red">{no_changes}</div>
  </div>
  <div class="stat-card">
    <div class="label">Change Rate</div>
    <div class="value {'green' if with_changes/total > 0.2 else 'amber' if with_changes/total > 0.1 else 'red'}">{with_changes/total*100:.0f}%</div>
  </div>
  <div class="stat-card">
    <div class="label">Total Time</div>
    <div class="value">{fmt_duration(total_time)}</div>
  </div>
  <div class="stat-card">
    <div class="label">Avg per Task</div>
    <div class="value">{fmt_duration(avg_time)}</div>
  </div>
  <div class="stat-card">
    <div class="label">Total Steps</div>
    <div class="value">{total_steps}</div>
  </div>
  <div class="stat-card">
    <div class="label">Avg Steps/Task</div>
    <div class="value">{total_steps/total:.1f}</div>
  </div>
</div>

<div class="section">
  <h2 class="section-title">By Repository</h2>
  <table>
    <tr><th>Repository</th><th>Tasks</th><th>Changes</th><th>Rate</th></tr>
    {"".join(repo_rows)}
  </table>
</div>

<div class="section">
  <h2 class="section-title">Step Type Distribution</h2>
  <div class="stats" style="padding:0;">
    <div class="stat-card">
      <div class="label">LLM Generation</div>
      <div class="value blue">{step_types.get('llm', 0)}</div>
    </div>
    <div class="stat-card">
      <div class="label">Read Operations</div>
      <div class="value" style="color:#29b6f6">{step_types.get('read', 0)}</div>
    </div>
    <div class="stat-card">
      <div class="label">Edit Operations</div>
      <div class="value green">{step_types.get('edit', 0)}</div>
    </div>
    <div class="stat-card">
      <div class="label">Test/Run</div>
      <div class="value" style="color:#ff9800">{step_types.get('test', 0)}</div>
    </div>
    <div class="stat-card">
      <div class="label">Other Commands</div>
      <div class="value">{step_types.get('other', 0)}</div>
    </div>
  </div>
</div>

<div class="legend">
  <div class="legend-item"><div class="legend-dot" style="background:#1565c0"></div>LLM Generation</div>
  <div class="legend-item"><div class="legend-dot" style="background:#29b6f6"></div>Read (ls, cat, grep, sed -n)</div>
  <div class="legend-item"><div class="legend-dot" style="background:#4caf50"></div>Edit (sed -i, python3 -c, cat &gt;)</div>
  <div class="legend-item"><div class="legend-dot" style="background:#ff9800"></div>Test (pytest, python)</div>
  <div class="legend-item"><div class="legend-dot" style="background:#37474f"></div>Other Commands</div>
</div>

<div class="filters">
  <button class="filter-btn active" onclick="filterTasks('all')">All ({total})</button>
  <button class="filter-btn" onclick="filterTasks('changes')">With Changes ({with_changes})</button>
  <button class="filter-btn" onclick="filterTasks('no-changes')">No Changes ({no_changes})</button>
  <input class="search-input" type="text" placeholder="Search tasks..." oninput="searchTasks(this.value)">
  <span style="color:#666;font-size:11px;margin-left:8px;">Sort:</span>
  <span class="sort-btn" style="color:#888;" onclick="sortTasks('duration')">Duration</span>
  <span class="sort-btn" style="color:#888;" onclick="sortTasks('steps')">Steps</span>
</div>

<div id="task-list">
{all_tasks_html}
</div>

<div id="tooltip" class="tooltip">
  <div class="tip-label"></div>
  <div class="tip-detail"></div>
</div>

{js}

</body>
</html>
"""

    with open(output_path, "w") as f:
        f.write(html_content)

    print(f"Generated: {output_path}")
    print(f"  Tasks: {total}")
    print(f"  With changes: {with_changes}")
    print(f"  No changes: {no_changes}")
    print(f"  Total time: {fmt_duration(total_time)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SWE-bench Pro visualization")
    parser.add_argument("--results-dir", default="swebench_results", help="Results directory")
    parser.add_argument("--output", default="swebench_view.html", help="Output HTML file")
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    results = load_results(results_dir)
    summary = load_summary(results_dir)
    swebench_tasks = load_swebench_tasks()

    if not results:
        print(f"No results found in {results_dir}")
        exit(1)

    generate_html(results, summary, swebench_tasks, args.output)
