#!/usr/bin/env python3
"""Merge per-task traces into a unified merged_trace.jsonl for visualization.

Usage:
    python3 scripts/merge_traces.py --results-dir results --run-id 0027

Reads:
    - {results_dir}/traces/{task_id}/trace.jsonl
    - {results_dir}/{run_id}_gpt-oss-120b.json (for scores)

Writes:
    - {results_dir}/{run_id}_merged_trace.jsonl
    - {results_dir}/{run_id}_trace_summary.json
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from collections import defaultdict


def format_ts(dt: datetime) -> str:
    """Format as YYYY-MM-DD hh:mm:ss.xxx."""
    return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"


def parse_ts(ts_str: str) -> datetime:
    """Parse ISO or formatted timestamp string."""
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except Exception:
        try:
            return datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
        except Exception:
            return datetime.now()


def compute_row_assignment(events: list[dict]) -> list[dict]:
    """Assign row numbers to prevent overlapping events in Gantt chart.

    Events that overlap in time with the current row go to the next row.
    """
    rows: list[list[dict]] = []

    for ev in events:
        start = parse_ts(ev.get("start_ts", ""))
        end = parse_ts(ev.get("end_ts", ""))
        if start == end:
            # Use a small duration for point events
            end = start

        placed = False
        for row_idx, row_events in enumerate(rows):
            # Check if this event overlaps with any event in the row
            overlaps = False
            for re in row_events:
                rs = parse_ts(re.get("start_ts", ""))
                re_ = parse_ts(re.get("end_ts", ""))
                if rs == re_:
                    re_ = rs
                # Overlap check
                if start < re_ and end > rs:
                    overlaps = True
                    break
            if not overlaps:
                ev["row"] = row_idx
                row_events.append(ev)
                placed = True
                break

        if not placed:
            ev["row"] = len(rows)
            rows.append([ev])

    return events


def merge_traces(traces_dir: Path, run_id: str, results_json: Path) -> dict:
    """Merge all per-task traces into a unified format."""

    # Load scores
    scores = {}
    if results_json.exists():
        data = json.loads(results_json.read_text(encoding="utf-8"))
        for task in data.get("tasks", []):
            scores[task["task_id"]] = task.get("grading", {}).get("mean", 0)

    all_merged: list[dict] = []
    task_summaries: list[dict] = []

    # Find all trace directories
    if not traces_dir.exists():
        print(f"No traces directory found at {traces_dir}")
        return {"events": [], "summaries": []}

    trace_dirs = sorted(traces_dir.glob("*/trace.jsonl"))

    for trace_path in trace_dirs:
        task_id = trace_path.parent.name
        events = []
        summary = None

        with open(trace_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)

                # Summary marker
                if "_summary" in entry:
                    summary = entry["_summary"]
                    continue

                entry["task_id"] = task_id
                entry["score"] = scores.get(task_id, 0)

                # Ensure timestamps are in the right format
                if "start_ts" in entry and not entry["start_ts"].startswith("20"):
                    entry["start_ts"] = format_ts(parse_ts(entry["start_ts"]))
                if "end_ts" in entry and entry["end_ts"] and not entry["end_ts"].startswith("20"):
                    entry["end_ts"] = format_ts(parse_ts(entry["end_ts"]))

                events.append(entry)

        # Compute row assignments within each task
        compute_row_assignment(events)

        all_merged.extend(events)

        # Build task summary
        if summary:
            summary["score"] = scores.get(task_id, 0)
            summary["event_count"] = len(events)
            task_summaries.append(summary)

    # Sort all events by task then timestamp
    all_merged.sort(key=lambda e: (e.get("task_id", ""), e.get("start_ts", "")))

    return {"events": all_merged, "summaries": task_summaries}


def compute_global_summary(summaries: list[dict], events: list[dict]) -> dict:
    """Compute aggregate metrics across all tasks."""
    if not summaries:
        return {}

    llm_events = [e for e in events if e.get("type") == "llm_call"]
    tool_events = [e for e in events if e.get("type") == "tool_use"]
    sub_agent_events = [e for e in events if e.get("agent_type", "").startswith("sub-agent")]

    total_tasks = len(summaries)
    total_time = sum(s.get("total_time_ms", 0) for s in summaries)
    total_llm_time = sum(s.get("total_llm_ms", 0) for s in summaries)
    total_tool_time = sum(s.get("total_tool_ms", 0) for s in summaries)

    all_cache_rates = [s.get("avg_cache_hit_rate", 0) for s in summaries if s.get("avg_cache_hit_rate")]

    durations = [s.get("total_time_ms", 0) for s in summaries]
    llm_calls = [s.get("llm_call_count", 0) for s in summaries]
    tool_calls = [s.get("tool_call_count", 0) for s in summaries]

    input_lengths = [len(e.get("input_prompt", "")) for e in llm_events if e.get("input_prompt")]
    output_lengths = [len(e.get("output_text", "")) for e in llm_events if e.get("output_text")]
    ttfts = [e.get("ttft_ms", 0) for e in llm_events if e.get("ttft_ms", 0) > 0]
    decodes = [e.get("decode_ms", 0) for e in llm_events if e.get("decode_ms", 0) > 0]
    llm_durations = [e.get("total_ms", 0) for e in llm_events if e.get("total_ms", 0) > 0]
    tool_durations = []
    for e in tool_events:
        d = e.get("total_ms", 0)
        if d > 0:
            tool_durations.append(d)
        elif e.get("start_ts") and e.get("end_ts"):
            try:
                t1 = parse_ts(e["start_ts"])
                t2 = parse_ts(e["end_ts"])
                d = int((t2 - t1).total_seconds() * 1000)
                if d > 0:
                    tool_durations.append(d)
            except Exception:
                pass

    return {
        "total_tasks": total_tasks,
        "avg_execution_time_ms": round(sum(durations) / max(total_tasks, 1), 1),
        "max_execution_time_ms": max(durations) if durations else 0,
        "avg_cache_hit_rate": round(sum(all_cache_rates) / max(len(all_cache_rates), 1), 4) if all_cache_rates else 0,
        "min_cache_hit_rate": round(min(all_cache_rates), 4) if all_cache_rates else 0,
        "max_cache_hit_rate": round(max(all_cache_rates), 4) if all_cache_rates else 0,
        "total_input_tokens": sum(s.get("total_input_tokens", 0) for s in summaries),
        "total_output_tokens": sum(s.get("total_output_tokens", 0) for s in summaries),
        "total_llm_calls": sum(llm_calls),
        "avg_llm_calls_per_task": round(sum(llm_calls) / max(total_tasks, 1), 1),
        "max_llm_calls": max(llm_calls) if llm_calls else 0,
        "min_llm_calls": min(llm_calls) if llm_calls else 0,
        "total_tool_calls": sum(tool_calls),
        "avg_tool_calls_per_task": round(sum(tool_calls) / max(total_tasks, 1), 1),
        "max_tool_calls": max(tool_calls) if tool_calls else 0,
        "min_tool_calls": min(tool_calls) if tool_calls else 0,
        "total_sub_agent_calls": len(sub_agent_events),
        "avg_input_length": round(sum(input_lengths) / max(len(input_lengths), 1), 1) if input_lengths else 0,
        "max_input_length": max(input_lengths) if input_lengths else 0,
        "avg_output_length": round(sum(output_lengths) / max(len(output_lengths), 1), 1) if output_lengths else 0,
        "max_output_length": max(output_lengths) if output_lengths else 0,
        "max_llm_call_ms": max(llm_durations) if llm_durations else 0,
        "avg_llm_call_ms": round(sum(llm_durations) / max(len(llm_durations), 1), 1) if llm_durations else 0,
        "max_tool_call_ms": max(tool_durations) if tool_durations else 0,
        "avg_tool_call_ms": round(sum(tool_durations) / max(len(tool_durations), 1), 1) if tool_durations else 0,
        "avg_prefill_ms": round(sum(ttfts) / max(len(ttfts), 1), 1) if ttfts else 0,
        "max_prefill_ms": max(ttfts) if ttfts else 0,
        "avg_decode_ms": round(sum(decodes) / max(len(decodes), 1), 1) if decodes else 0,
        "max_decode_ms": max(decodes) if decodes else 0,
        "llm_time_pct": round(total_llm_time / max(total_time, 1) * 100, 1) if total_time > 0 else 0,
        "tool_time_pct": round(total_tool_time / max(total_time, 1) * 100, 1) if total_time > 0 else 0,
    }


def compute_cache_hit_rate_timeline(events: list[dict], window_sec: int = 5) -> list[dict]:
    """Compute average cache hit rate over time windows.

    Assumes all tasks start from time 0, uses 5-second sampling windows.
    """
    if not events:
        return []

    llm_events = [e for e in events if e.get("type") == "llm_call" and e.get("cache_hit_rate") is not None]
    if not llm_events:
        return []

    # Find global time range (use event index as proxy since we don't have absolute times)
    # We'll use a simple approach: divide events into windows based on their order
    # Each event represents a point in time, we'll estimate the time based on position

    # Get timestamps and compute elapsed seconds from first event
    times_rates: list[tuple[float, float]] = []
    for ev in llm_events:
        ts_str = ev.get("start_ts", "")
        try:
            ts = parse_ts(ts_str)
            times_rates.append((ts.timestamp(), ev["cache_hit_rate"]))
        except Exception:
            pass

    if not times_rates:
        return []

    times_rates.sort(key=lambda x: x[0])
    t0 = times_rates[0][0]

    # Create time windows
    max_t = times_rates[-1][0]
    timeline: list[dict] = []
    t = t0
    while t <= max_t:
        window_rates = [r for ts, r in times_rates if t <= ts < t + window_sec]
        if window_rates:
            avg_rate = sum(window_rates) / len(window_rates)
            elapsed = round(t - t0, 1)
            timeline.append({
                "elapsed_sec": elapsed,
                "avg_cache_hit_rate": round(avg_rate, 4),
                "sample_count": len(window_rates),
            })
        t += window_sec

    return timeline


def main():
    parser = argparse.ArgumentParser(description="Merge PinchBench traces")
    parser.add_argument("--results-dir", default="results", help="Results directory")
    parser.add_argument("--run-id", help="Run ID (e.g., 0027)")
    parser.add_argument("--model", default="gpt-oss-120b", help="Model name slug")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    traces_dir = results_dir / "traces"
    run_id = args.run_id
    model = args.model

    # Auto-detect run_id if not specified
    if not run_id:
        json_files = list(results_dir.glob(f"*_*.json"))
        if json_files:
            # Pick the most recent one
            json_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
            fname = json_files[0].stem  # e.g., "0027_gpt-oss-120b"
            run_id = fname.split("_")[0]
            model = "_".join(fname.split("_")[1:])
            print(f"Auto-detected run_id={run_id}, model={model}")
        else:
            print("ERROR: No result JSON files found. Specify --run-id.")
            sys.exit(1)

    results_json = results_dir / f"{run_id}_{model}.json"

    print(f"Merging traces for run {run_id}...")
    print(f"  Traces dir: {traces_dir}")
    print(f"  Results: {results_json}")

    merged = merge_traces(traces_dir, run_id, results_json)
    events = merged["events"]
    summaries = merged["summaries"]

    if not events:
        print("No trace events found.")
        sys.exit(0)

    print(f"  Events: {len(events)}")
    print(f"  Tasks: {len(summaries)}")

    # Compute global summary
    global_summary = compute_global_summary(summaries, events)

    # Compute cache hit rate timeline
    cache_timeline = compute_cache_hit_rate_timeline(events, window_sec=5)

    # Write merged trace
    merged_path = results_dir / f"{run_id}_merged_trace.jsonl"
    with open(merged_path, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    print(f"  Merged trace: {merged_path}")

    # Write summary
    summary_data = {
        "run_id": run_id,
        "model": model,
        "global": global_summary,
        "per_task": summaries,
        "cache_timeline": cache_timeline,
    }
    summary_path = results_dir / f"{run_id}_trace_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    print(f"  Summary: {summary_path}")

    # Print key metrics
    print(f"\n=== Global Summary ===")
    print(f"  Tasks: {global_summary.get('total_tasks', 0)}")
    print(f"  Avg time: {global_summary.get('avg_execution_time_ms', 0)/1000:.1f}s")
    print(f"  Max time: {global_summary.get('max_execution_time_ms', 0)/1000:.1f}s")
    print(f"  Avg cache hit: {global_summary.get('avg_cache_hit_rate', 0)*100:.1f}%")
    print(f"  LLM calls: {global_summary.get('total_llm_calls', 0)}")
    print(f"  Tool calls: {global_summary.get('total_tool_calls', 0)}")
    print(f"  Avg TTFT: {global_summary.get('avg_prefill_ms', 0):.0f}ms")
    print(f"  Avg decode: {global_summary.get('avg_decode_ms', 0):.0f}ms")


if __name__ == "__main__":
    main()
