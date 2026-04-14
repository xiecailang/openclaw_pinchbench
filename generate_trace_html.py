#!/usr/bin/env python3
"""Generate an interactive HTML trace visualization from PinchBench results.

Usage:
    python3 generate_trace_html.py [--results-dir DIR] [--output FILE] [--model NAME]

Features:
- Gantt-style timeline with LLM calls (blue) and tool calls (colored by type)
- Tooltip with detailed metrics: tokens, cache rate, throughput, TTFT, decode time
- Per-request usage from per_request_usage.jsonl matched by timestamp
- Scores from benchmark result JSON files
- Zoom (drag ruler), sort, filter, sortable tables
"""

import argparse
import json
import os
import glob
import html
from datetime import datetime, timezone
from collections import defaultdict
import re


# ── Color palette ──────────────────────────────────────────────────────────
TOOL_COLORS = {
    "memory_search": "#9e9e9e",
    "memory_save": "#9e9e9e",
    "exec": "#4caf50",
    "bash": "#4caf50",
    "read": "#29b6f6",
    "Read": "#29b6f6",
    "write": "#ff5722",
    "Write": "#ff5722",
    "Edit": "#ff9800",
    "Grep": "#ab47bc",
    "Glob": "#00bcd4",
    "Agent": "#f44336",
    "TodoWrite": "#9e9e9e",
    "TaskCreate": "#9e9e9e",
    "TaskUpdate": "#9e9e9e",
    "AskUserQuestion": "#e91e63",
    "Skill": "#795548",
    "web_search": "#009688",
    "WebSearch": "#009688",
    "web_fetch": "#009688",
    "WebFetch": "#009688",
    "NotebookEdit": "#ff5722",
    "EnterPlanMode": "#9e9e9e",
    "ExitPlanMode": "#9e9e9e",
}
LLM_COLOR = "#1565c0"
UNKNOWN_TOOL_COLOR = "#e91e63"


def tool_color(name):
    return TOOL_COLORS.get(name, UNKNOWN_TOOL_COLOR)


def fmt_tokens(n):
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}k"
    return str(n)


def fmt_duration(seconds):
    if seconds < 0:
        return "0s"
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def fmt_ts(iso_str):
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%H:%M:%S")
    except Exception:
        return iso_str


def parse_iso_ts(iso_str):
    try:
        return datetime.fromisoformat(iso_str.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0


# ── Data loading ───────────────────────────────────────────────────────────
def load_benchmark_results(results_dir):
    """Load all *_gpt-oss-120b.json result files."""
    results = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*_gpt-oss-120b.json"))):
        run_id = os.path.basename(f).replace("_gpt-oss-120b.json", "")
        try:
            d = json.load(open(f))
            results[run_id] = d
        except:
            pass
    return results


def load_per_request_usage(results_dir):
    """Load per_request_usage.jsonl, return list sorted by response timestamp."""
    path = os.path.join(results_dir, "per_request_usage.jsonl")
    if not os.path.exists(path):
        return []
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                # Use ISO timestamp (response end time) for matching, not epoch_ms (request start)
                # The transcript records message timestamp at response time, so we need to compare apples to apples
                ts_iso = parse_iso_ts(d.get("timestamp", ""))
                epoch_ms = d.get("epoch_ms", 0)
                d["_ts_epoch"] = ts_iso if ts_iso else (epoch_ms / 1000.0 if epoch_ms else 0)
                entries.append(d)
    return sorted(entries, key=lambda x: x["_ts_epoch"])


def load_transcripts(results_dir):
    """Load all transcript JSONL files."""
    tasks = {}
    for tdir in sorted(glob.glob(os.path.join(results_dir, "*_transcripts"))):
        run_id = os.path.basename(tdir).replace("_transcripts", "")
        for jf in glob.glob(os.path.join(tdir, "*.jsonl")):
            task_name = os.path.splitext(os.path.basename(jf))[0]
            events = parse_transcript(jf)
            if events:
                key = f"{run_id}/{task_name}"
                tasks[key] = events
    return tasks


def parse_transcript(path):
    """Parse transcript, return list of events with timing and usage."""
    events = []
    session_ts = None
    messages = []

    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("type") == "session":
                session_ts = parse_iso_ts(d.get("timestamp", ""))
            elif d.get("type") == "message":
                messages.append(d)

    if not messages or not session_ts:
        return events

    prev_ts = session_ts
    for i, msg_entry in enumerate(messages):
        msg = msg_entry.get("message", {})
        role = msg.get("role", "")
        ts_str = msg_entry.get("timestamp", "")
        ts = parse_iso_ts(ts_str)
        offset = ts - session_ts if ts and session_ts else 0

        # Duration = time until next message
        next_ts = session_ts
        if i + 1 < len(messages):
            next_ts = parse_iso_ts(messages[i + 1].get("timestamp", "")) or ts
        duration = max(0.001, (next_ts - ts) if next_ts > ts else 1.0)

        # TTFT = time from previous non-assistant message to this assistant message
        ttft = 0
        if role == "assistant" and i > 0:
            for j in range(i - 1, -1, -1):
                prev_msg = messages[j].get("message", {})
                if prev_msg.get("role") != "assistant":
                    prev_assistant_ts = parse_iso_ts(messages[j].get("timestamp", ""))
                    ttft = ts - prev_assistant_ts if prev_assistant_ts else 0
                    break

        if role == "assistant":
            usage = msg.get("usage", {})
            input_tok = usage.get("input", 0) or 0
            output_tok = usage.get("output", 0) or 0
            cache_read = usage.get("cacheRead", 0) or 0

            content = msg.get("content", [])
            tool_calls = [b for b in content if isinstance(b, dict) and b.get("type") in ("toolCall", "tool_use")]
            has_thinking = any(isinstance(b, dict) and b.get("type") == "thinking" for b in content)
            # Estimate reasoning tokens from thinking text (~4 chars/token)
            reasoning_chars = 0
            for b in content:
                if isinstance(b, dict) and b.get("type") == "thinking":
                    reasoning_chars += len(b.get("thinking", ""))
            reasoning_tokens = reasoning_chars // 4 if reasoning_chars > 0 else 0
            tool_names = [b.get("name", "") for b in tool_calls]

            # Throughput = output_tokens / duration
            throughput = (output_tok / duration) if duration > 0 and output_tok > 0 else 0
            # Cache rate
            total_input = input_tok + cache_read
            cache_rate = (cache_read / total_input * 100) if total_input > 0 else 0

            events.append({
                "type": "llm",
                "offset": max(0, offset),
                "duration": duration,
                "color": LLM_COLOR,
                "label": "LLM",
                "usage": {"input": input_tok, "output": output_tok, "cacheRead": cache_read, "reasoning": reasoning_tokens},
                "tool_names": tool_names,
                "has_thinking": has_thinking,
                "ttft": ttft,
                "throughput": throughput,
                "cache_rate": cache_rate,
                "timestamp": ts_str,
                "_ts_epoch": ts,
            })

        elif role == "toolResult":
            tool_name = msg.get("toolName", "")
            content = msg.get("content", [])
            result_text = ""
            for block in (content if isinstance(content, list) else []):
                if isinstance(block, dict) and block.get("type") == "text":
                    result_text = block.get("text", "")
                    break

            events.append({
                "type": "tool",
                "offset": max(0, offset),
                "duration": duration,
                "color": tool_color(tool_name),
                "label": tool_name[:10] if tool_name else "Tool",
                "tool_name": tool_name,
                "result_preview": result_text[:500] if result_text else "",
                "timestamp": ts_str,
                "_ts_epoch": ts,
            })

        elif role == "user":
            content = msg.get("content", [])
            text = ""
            for block in (content if isinstance(content, list) else []):
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    break
            events.append({
                "type": "user",
                "offset": max(0, offset),
                "duration": 0.001,
                "color": "#607d8b",
                "label": "User",
                "text": text[:200] if text else "",
                "timestamp": ts_str,
                "_ts_epoch": ts,
            })

    return events


def match_usage_to_events(events, per_request_usage):
    """Match per_request_usage entries to LLM events by output token count + timestamp.

    Key fix: filter usage entries by timestamp proximity before matching.
    Without this, events from different runs can match the same output token count
    from a different run, causing wrong TTFT/decode values.
    """
    if not per_request_usage or not events:
        return

    llm_events = [e for e in events if e["type"] == "llm"]
    used_indices = set()

    # Build time-bounded windows: for each event, find usage entries within ±30s
    TIME_WINDOW = 30.0  # seconds

    for ev in llm_events:
        ev_output = ev["usage"].get("output", 0)
        ev_ts = ev.get("_ts_epoch", 0)

        # Filter candidates: same output tokens AND within time window
        best_idx = -1
        best_time_dist = float('inf')
        for i, u in enumerate(per_request_usage):
            if i in used_indices:
                continue
            if u.get("completion_tokens", 0) != ev_output:
                continue
            # If we have timestamps, prefer entries within time window
            u_ts = u.get("_ts_epoch", 0)
            if ev_ts > 0 and u_ts > 0:
                time_dist = abs(u_ts - ev_ts)
                if time_dist <= TIME_WINDOW and time_dist < best_time_dist:
                    best_idx = i
                    best_time_dist = time_dist
            elif best_idx < 0:
                # No timestamp info, fall back to first match
                best_idx = i

        if best_idx >= 0:
            u = per_request_usage[best_idx]
            used_indices.add(best_idx)
            ev["usage"]["input"] = u.get("prompt_tokens", 0) or 0
            ev["usage"]["output"] = u.get("completion_tokens", 0) or 0
            ev["usage"]["cacheRead"] = u.get("cached_tokens", 0) or 0
            ev["ttft_ms"] = u.get("ttft_ms", 0) or 0
            ev["decode_ms"] = u.get("decode_ms", 0) or 0
            total_input = ev["usage"]["input"]
            cache_read = ev["usage"]["cacheRead"]
            ev["cache_rate"] = (cache_read / total_input * 100) if total_input > 0 else 0
            if ev["duration"] > 0 and ev["usage"]["output"] > 0:
                ev["throughput"] = ev["usage"]["output"] / ev["duration"]


def build_tooltip(event):
    """Build HTML tooltip for an event."""
    parts = []
    ev_type = event["type"]

    if ev_type == "llm":
        parts.append("<b>LLM Call</b>")
        parts.append(f"Offset: {fmt_duration(event['offset'])}")
        parts.append(f"Duration: {fmt_duration(event['duration'])}")

        usage = event.get("usage", {})
        inp = usage.get("input", 0) or 0
        out = usage.get("output", 0) or 0
        cache = usage.get("cacheRead", 0) or 0
        reasoning = usage.get("reasoning", 0) or 0
        total_input = inp + cache
        text_output = out - reasoning

        parts.append(f"Prompt tokens: {fmt_tokens(total_input)}")
        parts.append(f"Output tokens: {fmt_tokens(out)}")
        if reasoning > 0:
            parts.append(f"  Reasoning: {fmt_tokens(reasoning)} | Text: {fmt_tokens(text_output)}")

        if cache > 0:
            parts.append(f"Cache read: {fmt_tokens(cache)} ({event.get('cache_rate', 0):.1f}%)")

        # TTFT
        ttft_ms = event.get("ttft_ms", 0)
        ttft = event.get("ttft", 0)
        if ttft_ms > 0:
            parts.append(f"TTFT: {ttft_ms:.0f}ms")
        elif ttft > 0:
            parts.append(f"TTFT: {fmt_duration(ttft)}")

        # Decode time
        decode_ms = event.get("decode_ms", 0)
        if decode_ms > 0:
            parts.append(f"Decode: {decode_ms:.0f}ms")

        # Throughput
        throughput = event.get("throughput", 0)
        if throughput > 0:
            parts.append(f"Throughput: {throughput:.1f} tok/s")

        # Tool calls
        tool_names = event.get("tool_names", [])
        if tool_names:
            parts.append(f"Tool calls: {', '.join(tool_names[:3])}")

    elif ev_type == "tool":
        tool_name = event.get("tool_name", "?")
        parts.append(f"<b>{html.escape(tool_name)}</b>")
        parts.append(f"Duration: {fmt_duration(event['duration'])}")
        result = event.get("result_preview", "")
        if result:
            preview = html.escape(result[:300])
            if len(result) > 300:
                preview += "..."
            parts.append(f"<br><i>Output:</i> {preview}")

    elif ev_type == "user":
        parts.append("<b>User Message</b>")
        text = event.get("text", "")
        if text:
            preview = html.escape(text[:200])
            if len(text) > 200:
                preview += "..."
            parts.append(preview)

    return "<br>".join(parts)


# ── HTML generation ────────────────────────────────────────────────────────

def load_task_descriptions(tasks_dir=None):
    """Load task .md files and extract prompt text from each."""
    if tasks_dir is None:
        # Default: look relative to script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        tasks_dir = os.path.join(script_dir, "skill", "tasks")
    if not os.path.isdir(tasks_dir):
        return {}
    descriptions = {}
    for md_file in glob.glob(os.path.join(tasks_dir, "*.md")):
        task_id = os.path.splitext(os.path.basename(md_file))[0]
        with open(md_file) as f:
            content = f.read()
        # Extract prompt section: between "## Prompt" and next "## " heading
        prompt_match = re.search(r'## Prompt\s*\n(.*?)(?=\n## |\Z)', content, re.DOTALL)
        if prompt_match:
            descriptions[task_id] = prompt_match.group(1).strip()
        else:
            descriptions[task_id] = ""
    return descriptions


def build_execution_summary(task_summaries, benchmark_results, task_descriptions):
    """Build HTML cards showing detailed per-task execution flow."""
    cards = []
    for s in task_summaries:
        task_id = s["task_id"]
        run_id = s["run_id"]
        detail_id = f"exec-{task_id}"
        badge = "PASS" if s["is_pass"] else ("FAIL" if s["is_fail"] else "PARTIAL")
        badge_color = "#4caf50" if s["is_pass"] else ("#f44336" if s["is_fail"] else "#ff9800")
        status_class = s["status_class"]

        # Get full prompt
        full_prompt = s.get("_task_prompt", "")

        # Get grading breakdown
        bench = benchmark_results.get(run_id, {})
        tasks_data = bench.get("tasks", [])
        task_result = None
        for t in tasks_data:
            if t.get("task_id") == task_id:
                task_result = t
                break
        grading_breakdown = {}
        if task_result:
            grading = task_result.get("grading", {})
            runs = grading.get("runs", [])
            if runs:
                grading_breakdown = runs[0].get("breakdown", {})

        # Build step-by-step flow
        evts = s.get("_events", [])
        steps = []
        for ev in evts:
            if ev["type"] == "llm":
                u = ev.get("usage", {})
                inp = u.get("input", 0) or 0
                out = u.get("output", 0) or 0
                cache = u.get("cacheRead", 0) or 0
                ttft = ev.get("ttft_ms", 0)
                decode = ev.get("decode_ms", 0)
                total_dur = fmt_duration(ev["duration"])
                tokens_info = f"in={fmt_tokens(inp + cache)} out={fmt_tokens(out)}"
                if cache > 0:
                    tokens_info += f" (cache={fmt_tokens(cache)})"
                time_info = f"TTFT={ttft}ms Decode={decode}ms" if ttft > 0 else ""
                tool_names = ev.get("tool_names", [])
                tool_info = f" tools=[{', '.join(str(t) for t in tool_names)}]" if tool_names else ""
                steps.append(f'<div class="flow-step flow-llm"><span class="flow-label">LLM</span><span class="flow-detail">{tokens_info} | {time_info} | dur={total_dur}{tool_info}</span></div>')
            elif ev["type"] == "tool":
                tn = ev.get("tool_name", "")
                dur = fmt_duration(ev["duration"])
                result = ev.get("result_preview", "")
                result_short = html.escape(result[:150])[:100]
                steps.append(f'<div class="flow-step flow-tool"><span class="flow-label">{html.escape(tn)}</span><span class="flow-detail">dur={dur} {result_short}</span></div>')
            elif ev["type"] == "user":
                pass  # user messages shown as prompt

        flow_html = "".join(steps) if steps else '<div class="flow-step">No events recorded</div>'

        # Build grading breakdown HTML
        grading_html = ""
        if grading_breakdown:
            grading_items = []
            for criterion, score in sorted(grading_breakdown.items()):
                check = "&#10003;" if score > 0 else "&#10007;"
                grading_items.append(
                    f'<span class="grading-item grading-{"pass" if score > 0 else "fail"}">{check} {html.escape(criterion)}</span>'
                )
            grading_html = '<div class="grading-breakdown">' + "".join(grading_items) + '</div>'

        # Failure/status reason
        reason_text = html.escape(s.get("failure_reason", ""))

        card = f'''<div class="exec-card {status_class}">
  <div class="exec-header" onclick="toggleExecDetail('{detail_id}')">
    <span class="exec-chevron">▸</span>
    <span class="exec-badge" style="color:{badge_color}">[{badge}]</span>
    <span class="exec-task">{html.escape(task_id)}</span>
    <span class="exec-meta">{fmt_duration(s["duration"])} | in={fmt_tokens(s["input_tokens"])} out={fmt_tokens(s["output_tokens"])} | {s["llm_calls"]} LLM, {s["tool_calls"]} tool</span>
  </div>
  <div class="exec-detail" id="{detail_id}" style="display:none">
    <div class="exec-prompt"><b>Prompt:</b><br>{html.escape(full_prompt)}</div>
    <div class="exec-flow-title"><b>Execution Flow:</b></div>
    <div class="exec-flow">{flow_html}</div>
    {grading_html}
    <div class="exec-reason"><b>{ "Status" if s["is_pass"] else "Issue" }:</b> {reason_text}</div>
  </div>
</div>
'''
        cards.append(card)
    return "".join(cards)


def build_task_summary_card(s):
    """Build a collapsible summary card for a task."""
    tid = s["task_id"]
    detail_id = f"detail-{tid}"
    badge = "PASS" if s["is_pass"] else ("FAIL" if s["is_fail"] else "PARTIAL")
    badge_color = "#4caf50" if s["is_pass"] else ("#f44336" if s["is_fail"] else "#ff9800")
    status_class = s["status_class"]
    tools_used = [t for t in s["tool_names"] if t]
    tools_str = ", ".join(tools_used[:5]) if tools_used else "none"

    prompt_text = html.escape(s["prompt_preview"])
    if len(s["prompt_preview"]) > 200:
        prompt_text += "..."

    return f'''<div class="summary-card {status_class}">
  <div class="summary-header" onclick="toggleSummaryDetail('{detail_id}')">
    <span class="summary-chevron">▸</span>
    <span class="summary-badge" style="color:{badge_color}">[{badge}]</span>
    <span class="summary-task">{html.escape(tid)}</span>
    <span class="summary-score">{s["score"]:.0%}</span>
    <span class="summary-time">{fmt_duration(s["duration"])}</span>
    <span class="summary-tokens">in={fmt_tokens(s["input_tokens"])} out={fmt_tokens(s["output_tokens"])}</span>
  </div>
  <div class="summary-detail" id="{detail_id}" style="display:none">
    <div class="summary-prompt"><b>Prompt:</b> {prompt_text}</div>
    <div><b>LLM calls:</b> {s["llm_calls"]} | <b>Tool calls:</b> {s["tool_calls"]}</div>
    <div><b>Tools used:</b> {html.escape(tools_str)}</div>
    <div class="summary-reason"><b>{ "Status" if s["is_pass"] else "Failure" }:</b> {html.escape(s["failure_reason"])}</div>
  </div>
</div>
'''


def generate_html(tasks, benchmark_results, per_request_usage, output_path, model_name="gpt-oss-120b", run_id_filter=None, task_descriptions=None):
    if run_id_filter:
        tasks = {k: v for k, v in tasks.items() if k.startswith(run_id_filter + "/")}
    # Calculate stats per task
    total_time = 0
    total_input = 0
    total_output = 0
    total_cache = 0
    total_llm_calls = 0
    total_tool_calls = 0

    task_rows_html = []
    task_stats = []

    for task_key, events in sorted(tasks.items()):
        if not events:
            continue

        run_id = task_key.split("/")[0] if "/" in task_key else ""
        task_id = task_key.split("/", 1)[1] if "/" in task_key else task_key

        # Match per-request usage
        match_usage_to_events(events, per_request_usage)

        # Get benchmark result - match by task_id
        bench = benchmark_results.get(run_id, {})
        tasks_data = bench.get("tasks", [])
        task_result = None
        for t in tasks_data:
            if t.get("task_id") == task_id:
                task_result = t
                break
        if task_result is None and tasks_data:
            task_result = tasks_data[0]
        grading = task_result.get("grading", {}) if task_result else {}
        score = grading.get("mean", 0) if grading else 0
        status = task_result.get("status", "?") if task_result else "?"
        bench_usage = task_result.get("usage", {}) if task_result else {}

        # Event stats
        llm_events = [e for e in events if e["type"] == "llm"]
        tool_events = [e for e in events if e["type"] == "tool"]
        task_duration = events[-1]["offset"] + events[-1]["duration"] if events else 0

        total_llm_calls += len(llm_events)
        total_tool_calls += len(tool_events)
        total_time += task_duration

        # Token stats: prefer benchmark result (accurate, not cumulative)
        if bench_usage:
            task_input = bench_usage.get("input_tokens", 0) + bench_usage.get("cache_read_tokens", 0)
            task_output = bench_usage.get("output_tokens", 0)
            task_cache = bench_usage.get("cache_read_tokens", 0)
        else:
            task_input = sum(e["usage"]["input"] + e["usage"]["cacheRead"] for e in llm_events)
            task_output = sum(e["usage"]["output"] for e in llm_events)
            task_cache = sum(e["usage"]["cacheRead"] for e in llm_events)

        total_input += task_input
        total_output += task_output
        total_cache += task_cache

        cache_rate = (task_cache / task_input * 100) if task_input > 0 else 0

        display_name = f"{run_id}/{task_id}"

        # Compute timing stats from events (needed before append)
        total_llm_time = sum(e["duration"] for e in llm_events)
        total_tool_time = sum(e["duration"] for e in tool_events)
        tool_call_counts = {}
        for ev in tool_events:
            tname = ev.get("tool_name", "unknown")
            tool_call_counts[tname] = tool_call_counts.get(tname, 0) + 1

        # Status badge
        is_pass = score >= 0.8
        is_fail = score < 0.5
        status_class = "status-pass" if is_pass else ("status-fail" if is_fail else "status-partial")

        task_stats.append({
            "name": task_key,
            "run_id": display_name,
            "duration": task_duration,
            "llm_calls": len(llm_events),
            "tool_calls": len(tool_events),
            "input_tokens": task_input,
            "output_tokens": task_output,
            "cache_read": task_cache,
            "cache_rate": cache_rate,
            "score": score,
            "status": status,
            "llm_time": total_llm_time,
            "tool_time": total_tool_time,
            "tool_call_counts": tool_call_counts,
            "is_pass": is_pass,
            "is_fail": is_fail,
            "status_class": status_class,
        })

        # Build timeline rows - merge sequential (non-overlapping) events into shared rows
        # Only split into separate rows when events overlap in time (parallel execution)
        TTFT_COLOR = "#1565c0"
        DECODE_COLOR = "#42a5f5"

        # Greedy bin-packing: sort by offset, place each event on first row where it doesn't overlap
        # Exclude user events (no meaningful duration in timeline)
        active_events = [e for e in events if e["duration"] > 0 and e["type"] != "user"]
        active_events.sort(key=lambda e: e["offset"])

        rows = []  # each row is a list of events (with adjusted offsets)
        row_end = []  # end time of last event on each row

        for ev in active_events:
            ev_start = ev["offset"]
            ev_dur = ev["duration"]
            placed = False
            for ri in range(len(rows)):
                if ev_start >= row_end[ri]:
                    # Sequential: adjust offset to close gap with previous event
                    adjusted = {**ev, "offset": row_end[ri]}
                    rows[ri].append(adjusted)
                    row_end[ri] = row_end[ri] + ev_dur
                    placed = True
                    break
            if not placed:
                rows.append([{**ev, "offset": ev_start}])
                row_end.append(ev_start + ev_dur)

        # Render each row as a single bar with contiguous colored segments
        # Segments within a row are placed contiguously (no gaps/overlaps)
        timeline_rows_html = []
        for row_idx, row_events in enumerate(rows):
            # Compute total raw duration for this row
            row_start = row_events[0]["offset"]
            row_end_time = max(e["offset"] + e["duration"] for e in row_events)
            row_raw_dur = row_end_time - row_start

            # Compute sqrt-scaled total width for the row
            if row_raw_dur > 0 and task_duration > 0:
                raw_pct = (row_raw_dur / task_duration * 100)
                row_width_pct = (raw_pct ** 0.5) / (100 ** 0.5) * 100
            else:
                row_width_pct = 100
            # First row always starts at 0
            row_start_pct = 0.0 if row_idx == 0 else (
                (row_start / task_duration * 100) if task_duration > 0 else 0
            )

            # Build segments: each takes a share proportional to its duration
            segments = []
            cursor = 0  # relative position within the row (in pct units)

            def build_llm_segment_tip(ev, part, ms_val):
                """Build rich tooltip for a single LLM segment (TTFT or Decode)."""
                usage = ev.get("usage", {})
                inp = usage.get("input", 0) or 0
                out = usage.get("output", 0) or 0
                cache = usage.get("cacheRead", 0) or 0
                reasoning = usage.get("reasoning", 0) or 0
                throughput = ev.get("throughput", 0)
                tool_names = ev.get("tool_names", [])
                tip = f'<b>LLM {part}</b><br>{ms_val:.0f}ms'
                tip += f'<br>Offset: {fmt_duration(ev["offset"])}'
                tip += f'<br>Total duration: {fmt_duration(ev["duration"])}'
                if inp + cache > 0:
                    tip += f'<br>Prompt: {fmt_tokens(inp + cache)}'
                tip += f'<br>Completion: {fmt_tokens(out)}'
                if reasoning > 0:
                    tip += f'<br>  Reasoning: {fmt_tokens(reasoning)}'
                if cache > 0:
                    tip += f'<br>  Cache: {fmt_tokens(cache)}'
                if throughput > 0:
                    tip += f'<br>Throughput: {throughput:.1f} tok/s'
                if tool_names:
                    tip += f'<br>Tools: {", ".join(str(t) for t in tool_names[:3])}'
                return tip

            for ev in row_events:
                if ev["type"] == "user":
                    continue

                ev_raw = ev["duration"]
                seg_width = (ev_raw / row_raw_dur * row_width_pct) if row_raw_dur > 0 else row_width_pct

                if ev["type"] == "llm":
                    ttft_ms = ev.get("ttft_ms", 0)
                    decode_ms = ev.get("decode_ms", 0)
                    total_ms = ttft_ms + decode_ms
                    if total_ms > 0:
                        ttft_w = (ttft_ms / total_ms * seg_width)
                        decode_w = (decode_ms / total_ms * seg_width)
                        tip_ttft = build_llm_segment_tip(ev, "TTFT", ttft_ms)
                        tip_decode = build_llm_segment_tip(ev, "Decode", decode_ms)
                        segments.append((cursor, ttft_w, TTFT_COLOR, tip_ttft))
                        segments.append((cursor + ttft_w, decode_w, DECODE_COLOR, tip_decode))
                    else:
                        tip = build_tooltip(ev)
                        segments.append((cursor, seg_width, "#7986cb", tip))
                elif ev["type"] == "tool":
                    tip = build_tooltip(ev)
                    segments.append((cursor, seg_width, ev.get("color", "#888"), tip))

                cursor += seg_width

            # Build row HTML with absolute positioning
            seg_html = ""
            for seg_off, seg_w, seg_color, seg_tip in segments:
                abs_left = row_start_pct + seg_off
                seg_html += (
                    f'<div class="ev-bar-fill" style="background:{seg_color};width:{seg_w}%;margin-left:{abs_left}%" '
                    f'data-tip="{html.escape(seg_tip)}"></div>'
                )
            timeline_rows_html.append(
                f'<div class="ev-bar">'
                f'<div class="ev-bar-track">{seg_html}</div>'
                f'</div>'
            )

        status_badge = "PASS" if is_pass else ("FAIL" if is_fail else "PARTIAL")
        badge_color = "#4caf50" if is_pass else ("#f44336" if is_fail else "#ff9800")

        # Build event detail rows
        event_rows_html = []
        for ev in events:
            ev_type = ev.get("type", "")
            ev_label = html.escape(ev.get("label", ""))
            ev_ts = fmt_ts(ev.get("timestamp", ""))
            ev_dur = fmt_duration(ev.get("duration", 0))
            ev_color = ev.get("color", "#888")

            # Extra info
            extra = ""
            if ev_type == "llm":
                u = ev.get("usage", {})
                inp = u.get("input", 0)
                out = u.get("output", 0)
                cache = u.get("cacheRead", 0)
                extra = f"in={fmt_tokens(inp+cache)} out={fmt_tokens(out)}"
                if ev.get("ttft_ms", 0) > 0:
                    extra += f" TTFT={ev['ttft_ms']:.0f}ms"
                if ev.get("decode_ms", 0) > 0:
                    extra += f" decode={ev['decode_ms']:.0f}ms"
            elif ev_type == "tool":
                result = html.escape(ev.get("result_preview", "")[:150])
                if result:
                    extra = result
            elif ev_type == "user":
                extra = html.escape(ev.get("text", "")[:150])

            event_rows_html.append(
                f'<div class="event-row" data-task-idx="{len(task_rows_html)}">'
                f'<div class="ev-time" title="{ev_ts}">{ev_ts}</div>'
                f'<div class="ev-type" style="border-left:3px solid {ev_color}">{ev_label}</div>'
                f'<div class="ev-dur">{ev_dur}</div>'
                f'<div class="ev-info">{extra}</div>'
                f'</div>'
            )

        status_icon = "✓" if status == "success" else "✗" if status == "failed" else "?"
        score_str = f"{score:.0%}" if score is not None and isinstance(score, (int, float)) else "-"
        n_events = len(events)

        row_html = (
            f'<div class="row" data-total="{task_duration:.3f}" data-task-key="{html.escape(task_key)}">'
            f'<div class="task-id" title="{html.escape(task_key)}">'
            f'<span class="status-badge {status_class}" style="color:{badge_color}">[{status_badge}]</span> '
            f'<b>{html.escape(display_name)}</b> '
            f'<span style="color:#888">score={score_str} events={n_events}</span></div>'
            f'<div class="timeline">{"".join(timeline_rows_html)}</div>'
            f'<div class="duration">{fmt_duration(task_duration)}</div>'
            f'</div>'
        )
        task_rows_html.append(row_html)

    # Sort task_stats by duration
    task_stats.sort(key=lambda x: -x["duration"])

    # Per-request usage table rows
    usage_table_rows = []
    for i, u in enumerate(per_request_usage[:100]):  # Limit to 100 rows
        pt = u.get("prompt_tokens", 0)
        ct = u.get("cached_tokens", 0)
        co = u.get("completion_tokens", 0)
        rate = (ct / pt * 100) if pt > 0 else 0
        ttft = u.get("ttft_ms", 0) or 0
        decode = u.get("decode_ms", 0) or 0
        usage_table_rows.append(
            f'<tr>'
            f'<td data-sort="{i+1}">{i+1}</td>'
            f'<td>{u.get("ts","")[:19]}</td>'
            f'<td data-sort="{pt}">{fmt_tokens(pt)}</td>'
            f'<td data-sort="{ct}">{fmt_tokens(ct)}</td>'
            f'<td data-sort="{co}">{fmt_tokens(co)}</td>'
            f'<td data-sort="{rate:.1f}">{rate:.1f}%</td>'
            f'<td data-sort="{ttft}">{ttft}ms</td>'
            f'<td data-sort="{decode}">{decode}ms</td>'
            f'</tr>'
        )

    # Task stats table rows
    stats_table_rows = []
    for i, s in enumerate(task_stats):
        stats_table_rows.append(
            f'<tr>'
            f'<td data-sort="{i+1}">{i+1}</td>'
            f'<td data-sort="{s["run_id"]}">{html.escape(s["run_id"])}</td>'
            f'<td data-sort="{s["score"]}">{s["score"]:.0%}</td>'
            f'<td data-sort="{s["status"]}">{s["status"]}</td>'
            f'<td data-sort="{s["duration"]:.1f}">{fmt_duration(s["duration"])}</td>'
            f'<td data-sort="{s["llm_calls"]}">{s["llm_calls"]}</td>'
            f'<td data-sort="{s["tool_calls"]}">{s["tool_calls"]}</td>'
            f'<td data-sort="{s["input_tokens"]}">{fmt_tokens(s["input_tokens"])}</td>'
            f'<td data-sort="{s["output_tokens"]}">{fmt_tokens(s["output_tokens"])}</td>'
            f'<td data-sort="{s["cache_read"]}">{fmt_tokens(s["cache_read"])}</td>'
            f'<td data-sort="{s["cache_rate"]:.1f}">{s["cache_rate"]:.1f}%</td>'
            f'</tr>'
        )

    # Compute overall statistics
    total_llm_time = sum(s["llm_time"] for s in task_stats)
    total_tool_time = sum(s["tool_time"] for s in task_stats)
    total_exec_time = total_llm_time + total_tool_time
    llm_time_pct = (total_llm_time / total_exec_time * 100) if total_exec_time > 0 else 0
    tool_time_pct = (total_tool_time / total_exec_time * 100) if total_exec_time > 0 else 0

    # Aggregate tool call counts
    all_tool_counts = {}
    for s in task_stats:
        for tool, count in s["tool_call_counts"].items():
            all_tool_counts[tool] = all_tool_counts.get(tool, 0) + count

    # Pass/fail counts
    n_pass = sum(1 for s in task_stats if s["is_pass"])
    n_fail = sum(1 for s in task_stats if s["is_fail"])
    n_partial = len(task_stats) - n_pass - n_fail

    avg_score = (sum(s["score"] for s in task_stats) / len(task_stats)) if task_stats else 0

    # Tool table rows
    tool_table_rows = ""
    for tool, count in sorted(all_tool_counts.items(), key=lambda x: -x[1]):
        color = tool_color(tool)
        tool_table_rows += f'<tr><td style="border-left:3px solid {color};padding-left:8px">{html.escape(tool)}</td><td>{count}</td></tr>'

    # Analyze each task for summary
    task_summaries = []
    for s in task_stats:
        task_key = s["name"]
        run_id = task_key.split("/")[0]
        task_id = task_key.split("/", 1)[1] if "/" in task_key else task_key

        # Find the benchmark task data
        bench = benchmark_results.get(run_id, {})
        tasks_data = bench.get("tasks", [])
        task_result = None
        for t in tasks_data:
            if t.get("task_id") == task_id:
                task_result = t
                break

        # Get task prompt from events
        evts = tasks.get(task_key, [])
        user_msgs = [e for e in evts if e["type"] == "user"]
        prompt_text = user_msgs[0].get("text", "") if user_msgs else ""
        prompt_preview = prompt_text[:200].split('\n')[0] if prompt_text else ""
        full_prompt = task_descriptions.get(task_id, prompt_text) if task_descriptions else prompt_text

        # Get last assistant message text
        llm_events_list = [e for e in evts if e["type"] == "llm"]
        tool_events_list = [e for e in evts if e["type"] == "tool"]
        last_llm_text = llm_events_list[-1].get("tool_names", "") if llm_events_list else ""

        # Determine failure reason
        failure_reason = ""
        tool_names_used = [e.get("tool_name", "") for e in tool_events_list]

        if s["is_pass"]:
            failure_reason = "PASS"
        else:
            # Check if exec approval gate was hit
            has_approval_text = False
            for ev in evts:
                if ev["type"] == "llm":
                    usage_out = ev["usage"].get("output", 0)
                    # Check if output is just an approval command
                    if usage_out < 50:
                        # likely approval text
                        pass
            has_exec = any("exec" in t for t in tool_names_used if t)
            has_approve = False

            # Check if model output contains /approve
            for ev in llm_events_list:
                tool_n = ev.get("tool_names", "")
                if isinstance(tool_n, str):
                    tool_n = [tool_n]
                if tool_n and any("approve" in str(t).lower() for t in tool_n):
                    has_approve = True

            # Check if any tool failed
            tool_errors = []
            for ev in tool_events_list:
                result = ev.get("result_preview", "")
                if "error" in result.lower() or "fetch failed" in result.lower() or "403" in result:
                    tool_errors.append(ev.get("tool_name", ""))

            # Check if model has very few output tokens
            low_output = s["output_tokens"] < 100

            # Categorize failure
            if has_exec and low_output and s["output_tokens"] < 100:
                failure_reason = f"exec approval gate blocked shell command. Model output /approve as text. Output: {s['output_tokens']} tokens."
            elif tool_errors:
                failed_tools = ", ".join(set(tool_errors))
                failure_reason = f"Tool failures: {failed_tools}. Network likely restricted. Output: {s['output_tokens']} tokens."
            elif low_output:
                failure_reason = f"Very low output ({s['output_tokens']} tokens). Model may have refused or given minimal response."
            else:
                failure_reason = f"Output quality insufficient for grading criteria. Output: {s['output_tokens']} tokens."

        task_summaries.append({
            "task_id": task_id,
            "run_id": run_id,
            "score": s["score"],
            "status": s["status"],
            "status_class": s["status_class"],
            "is_pass": s["is_pass"],
            "is_fail": s["is_fail"],
            "duration": s["duration"],
            "llm_calls": s["llm_calls"],
            "tool_calls": s["tool_calls"],
            "input_tokens": s["input_tokens"],
            "output_tokens": s["output_tokens"],
            "tool_names": tool_names_used,
            "failure_reason": failure_reason,
            "prompt_preview": prompt_preview,
            "_events": evts,
            "_task_prompt": full_prompt,
        })

    # Pass summary data to JS
    task_summaries_json = json.dumps(task_summaries, ensure_ascii=False)
    task_detail_rows = []
    for i, s in enumerate(task_stats):
        tools_str = ", ".join(f"{t}:{c}" for t, c in sorted(s["tool_call_counts"].items(), key=lambda x: -x[1])[:3])
        task_detail_rows.append(
            f'<tr class="row-{s["status_class"]}">'
            f'<td data-sort="{i+1}">{i+1}</td>'
            f'<td data-sort="{s["run_id"]}">{html.escape(s["run_id"])}</td>'
            f'<td data-sort="{s["score"]}"><span class="status-badge" style="color:{("#4caf50" if s["is_pass"] else "#f44336" if s["is_fail"] else "#ff9800")}">{s["score"]:.0%}</span></td>'
            f'<td data-sort="{s["duration"]:.1f}">{fmt_duration(s["duration"])}</td>'
            f'<td data-sort="{s["llm_time"]:.1f}">{fmt_duration(s["llm_time"])}</td>'
            f'<td data-sort="{s["tool_time"]:.1f}">{fmt_duration(s["tool_time"])}</td>'
            f'<td data-sort="{s["llm_calls"]}">{s["llm_calls"]}</td>'
            f'<td data-sort="{s["tool_calls"]}">{s["tool_calls"]}</td>'
            f'<td data-sort="{s["input_tokens"]}">{fmt_tokens(s["input_tokens"])}</td>'
            f'<td data-sort="{s["output_tokens"]}">{fmt_tokens(s["output_tokens"])}</td>'
            f'<td data-sort="{s["cache_read"]}">{fmt_tokens(s["cache_read"])}</td>'
            f'<td>{html.escape(tools_str)}</td>'
            f'</tr>'
        )

    agg_cache_rate = (total_cache / total_input * 100) if total_input > 0 else 0

    # Build execution detail HTML
    exec_summary_html = build_execution_summary(task_summaries, benchmark_results, task_descriptions or {})

    html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PinchBench Trace — {html.escape(model_name)}</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#1a1a2e; color:#e0e0e0; }}
.header {{ padding:16px 20px; background:#16213e; border-bottom:1px solid #2a2a4a; }}
.header h1 {{ font-size:18px; font-weight:600; margin-bottom:10px; }}
.stats {{ display:flex; gap:20px; flex-wrap:wrap; font-size:13px; color:#a0a0b0; }}
.stats b {{ color:#e0e0e0; }}
.legend {{ display:flex; gap:12px; flex-wrap:wrap; margin-top:10px; font-size:11px; }}
.legend-item {{ display:flex; align-items:center; gap:4px; }}
.legend-dot {{ width:10px; height:10px; border-radius:2px; }}
.controls {{ padding:8px 20px; background:#16213e; border-bottom:1px solid #2a2a4a; font-size:13px; display:flex; align-items:center; gap:12px; flex-wrap:wrap; }}
.controls label {{ color:#a0a0b0; }}
.controls select, .controls input {{ background:#2a2a4a; color:#e0e0e0; border:1px solid #3a3a5a; border-radius:4px; padding:2px 6px; font-size:12px; }}
.chart {{ overflow-x:auto; overflow-y:visible; }}
.ruler-row {{ display:flex; border-bottom:2px solid #2a2a4a; }}
.ruler-spacer {{ width:320px; min-width:320px; }}
.ruler {{ flex:1; position:relative; height:22px; min-width:600px; cursor:crosshair; user-select:none; }}
.ruler-bg {{ position:absolute; top:0; left:0; width:100%; height:100%; background:repeating-linear-gradient(90deg,#2a2a4a 0,#2a2a4a 1px,transparent 1px,transparent 10%); }}
.ruler-tick {{ position:absolute; top:0; font-size:10px; color:#607080; transform:translateX(-50%); line-height:22px; }}
.ruler-selection {{ position:absolute; top:0; height:100%; background:rgba(100,181,246,0.2); border-left:2px solid #64b5f6; border-right:2px solid #64b5f6; pointer-events:none; display:none; }}
.row {{ display:flex; border-bottom:1px solid #222244; align-items:flex-start; min-height:22px; }}
.row.status-pass {{ border-left:3px solid #4caf50; }}
.row.status-fail {{ border-left:3px solid #f44336; }}
.row.status-partial {{ border-left:3px solid #ff9800; }}
.row:hover {{ background:rgba(255,255,255,0.02); }}
.task-id {{ width:320px; min-width:320px; padding:2px 10px; font-size:11px; font-family:"SF Mono",Monaco,Consolas,monospace; overflow:hidden; white-space:nowrap; }}
.status-badge {{ font-weight:700; font-size:10px; font-family:monospace; }}
.status-pass {{ color:#4caf50; }}
.status-fail {{ color:#f44336; }}
.status-partial {{ color:#ff9800; }}
.timeline {{ flex:1; position:relative; min-width:600px; }}
.duration {{ width:60px; min-width:60px; text-align:right; padding:2px 10px; font-size:11px; color:#888; font-family:monospace; }}
.ev-bar {{ display:flex; align-items:center; height:18px; border-bottom:1px solid #1a1a3e; position:relative; }}
.ev-bar:hover {{ background:rgba(255,255,255,0.04); }}
.ev-bar-track {{ flex:1; position:relative; height:14px; }}
.ev-bar-fill {{ position:absolute; top:2px; height:10px; border-radius:2px; min-width:2px; cursor:pointer; }}
.ev-bar-fill:hover {{ filter:brightness(1.4); outline:1px solid #fff; }}
.ev-bar-label {{ width:80px; min-width:80px; text-align:center; font-size:10px; font-weight:600; color:#c0c0c0; padding:0 4px; }}
.ev-bar-dur {{ width:50px; min-width:50px; text-align:center; font-size:10px; color:#666; font-family:monospace; }}
.tip {{ display:none; position:fixed; z-index:9999; background:#2a2a4a; border:1px solid #4a4a6a; border-radius:6px; padding:10px 14px; font-size:12px; max-width:450px; line-height:1.6; box-shadow:0 4px 20px rgba(0,0,0,0.5); }}
.tip.show {{ display:block; }}
.tip b {{ color:#fff; }}
.tip i {{ color:#888; }}
.search-box {{ width:200px; }}
.stats-section {{ background:#16213e; border-top:2px solid #2a2a4a; padding:24px 20px; }}
.stats-section h2 {{ font-size:16px; font-weight:600; margin-bottom:16px; border-bottom:1px solid #2a2a4a; padding-bottom:8px; }}
.stat-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px 20px; margin-bottom:16px; }}
.stat-card {{ background:#1a1a2e; border:1px solid #2a2a4a; border-radius:6px; padding:10px 14px; }}
.stat-card .label {{ font-size:10px; color:#7080a0; text-transform:uppercase; letter-spacing:0.5px; }}
.stat-card .value {{ font-size:16px; font-weight:600; color:#e0e0e0; margin-top:2px; }}
.data-table {{ width:100%; border-collapse:collapse; font-size:12px; }}
.data-table th {{ text-align:left; padding:6px 8px; background:#1a1a2e; color:#8898b8; border-bottom:2px solid #2a2a4a; position:sticky; top:0; cursor:pointer; white-space:nowrap; }}
.data-table th:hover {{ color:#b0c0e0; }}
.data-table th .sort-arrow {{ font-size:10px; margin-left:4px; }}
.data-table td {{ padding:5px 8px; border-bottom:1px solid #222244; white-space:nowrap; }}
.data-table tr:hover {{ background:rgba(255,255,255,0.03); }}
.table-wrap {{ max-height:400px; overflow-y:auto; border:1px solid #2a2a4a; border-radius:6px; }}
.summary-section {{ padding:16px 24px 24px 24px; }}
.summary-section h2 {{ font-size:16px; font-weight:600; margin-bottom:16px; border-bottom:1px solid #2a2a4a; padding-bottom:8px; }}
.summary-card {{ background:#12122a; border:1px solid #2a2a4a; border-radius:6px; margin-bottom:4px; overflow:hidden; }}
.summary-card.status-pass {{ border-left:3px solid #4caf50; }}
.summary-card.status-fail {{ border-left:3px solid #f44336; }}
.summary-card.status-partial {{ border-left:3px solid #ff9800; }}
.summary-header {{ display:flex; align-items:center; padding:8px 12px; cursor:pointer; gap:8px; user-select:none; }}
.summary-header:hover {{ background:rgba(255,255,255,0.03); }}
.summary-chevron {{ font-size:12px; color:#7080a0; width:16px; text-align:center; transition:transform 0.2s; }}
.summary-chevron.open {{ transform:rotate(90deg); }}
.summary-badge {{ font-size:11px; font-weight:700; font-family:monospace; }}
.summary-task {{ font-size:13px; font-weight:600; color:#e0e0e0; flex:1; }}
.summary-score {{ font-size:12px; font-weight:600; color:#b0c0e0; font-family:monospace; }}
.summary-time {{ font-size:11px; color:#7080a0; font-family:monospace; }}
.summary-detail {{ display:none; padding:8px 12px 14px 36px; border-top:1px solid #2a2a4a; background:#0e0e22; font-size:12px; color:#a0b0c0; line-height:1.6; }}
.summary-tokens {{ font-family:monospace; font-size:11px; color:#7080a0; }}
.summary-prompt {{ margin-bottom:6px; font-size:12px; }}
.summary-reason {{ color:#ff8a80; margin-top:6px; }}
.summary-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:4px 16px; }}
.exec-section {{ padding:16px 24px 24px 24px; }}
.exec-section h2 {{ font-size:16px; font-weight:600; margin-bottom:16px; border-bottom:1px solid #2a2a4a; padding-bottom:8px; }}
.exec-card {{ background:#12122a; border:1px solid #2a2a4a; border-radius:8px; margin-bottom:8px; overflow:hidden; }}
.exec-card.status-pass {{ border-left:4px solid #4caf50; }}
.exec-card.status-fail {{ border-left:4px solid #f44336; }}
.exec-card.status-partial {{ border-left:4px solid #ff9800; }}
.exec-header {{ display:flex; align-items:center; padding:10px 14px; cursor:pointer; gap:10px; user-select:none; }}
.exec-header:hover {{ background:rgba(255,255,255,0.03); }}
.exec-chevron {{ font-size:14px; color:#7080a0; width:18px; text-align:center; transition:transform 0.2s; }}
.exec-chevron.open {{ transform:rotate(90deg); }}
.exec-badge {{ font-size:12px; font-weight:700; font-family:monospace; }}
.exec-task {{ font-size:14px; font-weight:600; color:#e0e0e0; flex:1; }}
.exec-meta {{ font-size:11px; color:#7080a0; font-family:monospace; }}
.exec-detail {{ display:none; padding:14px 16px 18px 32px; border-top:1px solid #2a2a4a; background:#0e0e22; font-size:12px; color:#a0b0c0; line-height:1.7; }}
.exec-prompt {{ background:#1a1a2e; border-radius:6px; padding:10px 14px; margin-bottom:12px; font-size:12px; color:#c0d0e0; line-height:1.6; white-space:pre-wrap; word-break:break-word; }}
.exec-flow-title {{ margin:12px 0 6px 0; }}
.exec-flow {{ background:#0a0a1a; border-radius:6px; padding:10px 14px; margin-bottom:10px; }}
.flow-step {{ padding:6px 0; border-bottom:1px solid #1a1a3a; display:flex; gap:12px; font-size:12px; }}
.flow-step:last-child {{ border-bottom:none; }}
.flow-llm {{ color:#90a0c0; }}
.flow-tool {{ color:#80c090; }}
.flow-label {{ font-weight:600; min-width:80px; font-family:monospace; font-size:11px; color:#7080a0; }}
.flow-detail {{ color:#a0b0c0; font-family:monospace; font-size:11px; }}
.grading-breakdown {{ display:flex; flex-wrap:wrap; gap:6px 12px; margin:10px 0; }}
.grading-item {{ font-size:11px; padding:2px 8px; border-radius:4px; font-family:monospace; }}
.grading-pass {{ background:rgba(76,175,80,0.15); color:#4caf50; }}
.grading-fail {{ background:rgba(244,67,54,0.15); color:#f44336; }}
.exec-reason {{ margin-top:10px; padding-top:8px; border-top:1px solid #2a2a4a; }}
</style>
</head>
<body>

<div class="header">
  <h1>PinchBench Execution Trace — {html.escape(model_name)}</h1>
  <div class="stats">
    <span>Runs: <b>{len(tasks)}</b></span>
    <span>Total time: <b>{fmt_duration(total_time)}</b></span>
    <span>LLM calls: <b>{total_llm_calls}</b></span>
    <span>Tool calls: <b>{total_tool_calls}</b></span>
    <span>Prompt tokens: <b>{fmt_tokens(total_input)}</b></span>
    <span>Output tokens: <b>{fmt_tokens(total_output)}</b></span>
    <span>Cache read: <b>{fmt_tokens(total_cache)}</b></span>
    <span>Cache rate: <b>{agg_cache_rate:.1f}%</b></span>
  </div>
  <div class="legend">
    <span class="legend-item"><span class="legend-dot" style="background:{LLM_COLOR}"></span>LLM</span>
    <span class="legend-item"><span class="legend-dot" style="background:#4caf50"></span>exec</span>
    <span class="legend-item"><span class="legend-dot" style="background:#42a5f5"></span>read</span>
    <span class="legend-item"><span class="legend-dot" style="background:#ff5722"></span>write</span>
    <span class="legend-item"><span class="legend-dot" style="background:#009688"></span>web_search/web_fetch</span>
    <span class="legend-item"><span class="legend-dot" style="background:#9e9e9e"></span>Other</span>
  </div>
</div>

<div class="controls">
  <label>Sort:
    <select id="sortSelect">
      <option value="duration">By Duration</option>
      <option value="name">By Name</option>
      <option value="score">By Score</option>
    </select>
  </label>
  <label>Filter: <input type="text" id="filterInput" class="search-box" placeholder="task name..."></label>
  <label>Status:
    <select id="statusFilter">
      <option value="all">All</option>
      <option value="pass">PASS only</option>
      <option value="fail">FAIL only</option>
      <option value="partial">PARTIAL only</option>
    </select>
  </label>
</div>

<div class="chart" id="chart">
  <div class="ruler-row">
    <div class="ruler-spacer"></div>
    <div class="ruler" id="ruler">
      <div class="ruler-bg"></div>
      <span class="ruler-tick" style="left:0%">0%</span>
      <span class="ruler-tick" style="left:25%">25%</span>
      <span class="ruler-tick" style="left:50%">50%</span>
      <span class="ruler-tick" style="left:75%">75%</span>
      <span class="ruler-tick" style="left:100%">100%</span>
    </div>
    <div class="duration"></div>
  </div>
{"".join(task_rows_html)}
</div>

<div id="tooltip" class="tip"></div>

<div class="stats-section">
  <h2>Overall Summary</h2>
  <div class="stat-grid">
    <div class="stat-card"><div class="label">Tasks</div><div class="value">{len(tasks)}</div></div>
    <div class="stat-card"><div class="label">Total Time</div><div class="value">{fmt_duration(total_time)}</div></div>
    <div class="stat-card"><div class="label">Avg Score</div><div class="value">{avg_score:.1%}</div></div>
    <div class="stat-card"><div class="label" style="color:#4caf50">PASS (≥80%)</div><div class="value">{n_pass}</div></div>
    <div class="stat-card"><div class="label" style="color:#ff9800">PARTIAL</div><div class="value">{n_partial}</div></div>
    <div class="stat-card"><div class="label" style="color:#f44336">FAIL (&lt;50%)</div><div class="value">{n_fail}</div></div>
    <div class="stat-card"><div class="label">LLM Calls</div><div class="value">{total_llm_calls}</div></div>
    <div class="stat-card"><div class="label">Tool Calls</div><div class="value">{total_tool_calls}</div></div>
  </div>

  <h2>Time Breakdown</h2>
  <div class="stat-grid">
    <div class="stat-card"><div class="label">LLM Time</div><div class="value">{fmt_duration(total_llm_time)}</div></div>
    <div class="stat-card"><div class="label">LLM Ratio</div><div class="value">{llm_time_pct:.1f}%</div></div>
    <div class="stat-card"><div class="label">Tool Time</div><div class="value">{fmt_duration(total_tool_time)}</div></div>
    <div class="stat-card"><div class="label">Tool Ratio</div><div class="value">{tool_time_pct:.1f}%</div></div>
    <div class="stat-card"><div class="label">Prompt Tokens</div><div class="value">{fmt_tokens(total_input)}</div></div>
    <div class="stat-card"><div class="label">Output Tokens</div><div class="value">{fmt_tokens(total_output)}</div></div>
    <div class="stat-card"><div class="label">Cache Read</div><div class="value">{fmt_tokens(total_cache)}</div></div>
    <div class="stat-card"><div class="label">Cache Rate</div><div class="value">{agg_cache_rate:.1f}%</div></div>
  </div>

  <h2>Tool Call Counts</h2>
  <div class="table-wrap" style="max-height:200px">
    <table class="data-table">
      <thead><tr><th>Tool</th><th>Calls</th></tr></thead>
      <tbody>{tool_table_rows}</tbody>
    </table>
  </div>

  <h2>Per-Task Details</h2>
  <div class="table-wrap">
    <table class="data-table">
      <thead><tr>
        <th>#<span class="sort-arrow"></span></th>
        <th>Task<span class="sort-arrow"></span></th>
        <th>Score<span class="sort-arrow"></span></th>
        <th>Duration<span class="sort-arrow"></span></th>
        <th>LLM Time<span class="sort-arrow"></span></th>
        <th>Tool Time<span class="sort-arrow"></span></th>
        <th>LLM<span class="sort-arrow"></span></th>
        <th>Tools<span class="sort-arrow"></span></th>
        <th>Prompt<span class="sort-arrow"></span></th>
        <th>Output<span class="sort-arrow"></span></th>
        <th>Cache<span class="sort-arrow"></span></th>
        <th>Tools Used<span class="sort-arrow"></span></th>
      </tr></thead>
      <tbody>{"".join(task_detail_rows)}</tbody>
    </table>
  </div>

  {"<h2>Per-Request Usage</h2><div class='table-wrap'><table class='data-table'><thead><tr><th>#<span class=\"sort-arrow\"></span></th><th>Timestamp<span class=\"sort-arrow\"></span></th><th>Prompt<span class=\"sort-arrow\"></span></th><th>Cached<span class=\"sort-arrow\"></span></th><th>Output<span class=\"sort-arrow\"></span></th><th>Rate<span class=\"sort-arrow\"></span></th><th>TTFT<span class=\"sort-arrow\"></span></th><th>Decode<span class=\"sort-arrow\"></span></th></tr></thead><tbody>" + "".join(usage_table_rows) + "</tbody></table></div>" if usage_table_rows else ""}
</div>

<script>
(function(){{
  const tip = document.getElementById('tooltip');
  const chart = document.getElementById('chart');

  chart.addEventListener('mouseover', e => {{
    const bar = e.target.closest('.ev-bar-fill');
    if (!bar) {{ tip.classList.remove('show'); return; }}
    tip.innerHTML = bar.getAttribute('data-tip');
    tip.classList.add('show');
  }});
  chart.addEventListener('mousemove', e => {{
    if (!tip.classList.contains('show')) return;
    let x = e.clientX + 14, y = e.clientY + 14;
    if (x + tip.offsetWidth > window.innerWidth - 10) x = e.clientX - tip.offsetWidth - 8;
    if (y + tip.offsetHeight > window.innerHeight - 10) y = e.clientY - tip.offsetHeight - 8;
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }});
  chart.addEventListener('mouseout', e => {{
    if (!e.target.closest('.ev-bar-fill')) tip.classList.remove('show');
  }});

  const sortSelect = document.getElementById('sortSelect');
  const filterInput = document.getElementById('filterInput');
  const statusFilter = document.getElementById('statusFilter');
  sortSelect.addEventListener('change', resort);
  filterInput.addEventListener('input', resort);
  statusFilter.addEventListener('change', resort);

  function resort() {{
    const filter = filterInput.value.toLowerCase();
    const status = statusFilter.value;
    const rows = Array.from(chart.querySelectorAll('.row'));
    rows.forEach(r => {{
      const id = r.querySelector('.task-id').textContent.toLowerCase();
      const matchText = id.includes(filter);
      let matchStatus = true;
      if (status === 'pass') matchStatus = r.classList.contains('status-pass');
      else if (status === 'fail') matchStatus = r.classList.contains('status-fail');
      else if (status === 'partial') matchStatus = r.classList.contains('status-partial');
      r.style.display = (matchText && matchStatus) ? '' : 'none';
    }});
    const visible = rows.filter(r => r.style.display !== 'none');
    visible.sort((a, b) => {{
      if (sortSelect.value === 'name') return a.querySelector('.task-id').textContent.localeCompare(b.querySelector('.task-id').textContent);
      if (sortSelect.value === 'score') {{
        const sa = a.querySelector('.task-id').textContent.match(/score=([\\d.]+%|-)/);
        const sb = b.querySelector('.task-id').textContent.match(/score=([\\d.]+%|-)/);
        const va = sa && sa[1] !== '-' ? parseFloat(sa[1]) / 100 : -1;
        const vb = sb && sb[1] !== '-' ? parseFloat(sb[1]) / 100 : -1;
        return vb - va;
      }}
      return parseFloat(b.dataset.total) - parseFloat(a.dataset.total);
    }});
    visible.forEach(r => chart.appendChild(r));
  }}

  document.querySelectorAll('.data-table').forEach(tbl => {{
    const headers = tbl.querySelectorAll('th');
    let sortCol = -1, sortAsc = true;
    headers.forEach((th, ci) => {{
      th.addEventListener('click', () => {{
        if (sortCol === ci) sortAsc = !sortAsc; else {{ sortCol = ci; sortAsc = true; }}
        const tbody = tbl.querySelector('tbody');
        const rows = Array.from(tbody.querySelectorAll('tr'));
        rows.sort((a, b) => {{
          const va = a.children[ci].dataset.sort || a.children[ci].textContent;
          const vb = b.children[ci].dataset.sort || b.children[ci].textContent;
          const na = parseFloat(va), nb = parseFloat(vb);
          if (!isNaN(na) && !isNaN(nb)) return sortAsc ? na - nb : nb - na;
          return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
        }});
        rows.forEach(r => tbody.appendChild(r));
        headers.forEach(h => h.querySelector('.sort-arrow').textContent = '');
        th.querySelector('.sort-arrow').textContent = sortAsc ? '\\u25b2' : '\\u25bc';
      }});
    }});
  }});
}})();
</script>

<!-- Task Summaries -->
<div class="summary-section">
  <h2 class="summary-toggle" onclick="toggleAllSummaries()">Task Execution Summary ▾</h2>
  <div class="summary-grid" id="summaryGrid">
    {"".join(build_task_summary_card(s) for s in task_summaries)}
  </div>
</div>

<!-- Execution Detail -->
<div class="exec-section">
  <h2>Task Execution Detail</h2>
  {exec_summary_html}
</div>

<script>
function toggleAllSummaries() {{
  const grid = document.getElementById('summaryGrid');
  grid.style.display = grid.style.display === 'none' ? '' : 'none';
}}
function toggleSummaryDetail(id) {{
  const d = document.getElementById(id);
  const header = d && d.previousElementSibling;
  const chevron = header && header.querySelector('.summary-chevron');
  if (d) {{
    const isOpen = d.style.display === 'none';
    d.style.display = isOpen ? '' : 'none';
    if (chevron) chevron.classList.toggle('open', isOpen);
  }}
}}
function toggleExecDetail(id) {{
  const d = document.getElementById(id);
  const header = d && d.previousElementSibling;
  const chevron = header && header.querySelector('.exec-chevron');
  if (d) {{
    const isOpen = d.style.display === 'none';
    d.style.display = isOpen ? '' : 'none';
    if (chevron) chevron.classList.toggle('open', isOpen);
  }}
}}
</script>
</body>
</html>'''

    with open(output_path, 'w') as f:
        f.write(html_content)

    print(f"Generated: {output_path}")
    print(f"  Runs: {len(tasks)}")
    print(f"  Total time: {fmt_duration(total_time)}")
    print(f"  LLM calls: {total_llm_calls}, Tool calls: {total_tool_calls}")
    print(f"  Cache rate: {agg_cache_rate:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Generate PinchBench trace visualization")
    parser.add_argument("--results-dir", default="results", help="Results directory")
    parser.add_argument("--output", default="trace_view.html", help="Output HTML file")
    parser.add_argument("--model", default="gpt-oss-120b", help="Model name")
    parser.add_argument("--run-id", default=None, help="Filter to specific run ID (e.g., 0018)")
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    if not os.path.isdir(results_dir):
        print(f"Error: directory not found: {results_dir}")
        return

    benchmark_results = load_benchmark_results(results_dir)
    per_request_usage = load_per_request_usage(results_dir)
    tasks = load_transcripts(results_dir)
    task_descriptions = load_task_descriptions()

    if not tasks:
        print(f"No transcript data found in {results_dir}")
        return

    generate_html(tasks, benchmark_results, per_request_usage, args.output, args.model, args.run_id, task_descriptions)


if __name__ == "__main__":
    main()