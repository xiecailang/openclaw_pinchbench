#!/usr/bin/env python3
"""
PinchBench Results Analyzer

Analyzes PinchBench results combined with vLLM metrics collection.
Produces per-task and aggregate statistics including:
- Token usage (input/output)
- KV cache hit rate
- First token latency (TTFT)
- Decode latency
- Throughput
- Request patterns

Usage:
    python analyze_results.py --run-dir <run_directory>
    python analyze_results.py --results-dir <results_directory> --run-id <run_id>
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


def load_json(path: Path) -> dict:
    """Load JSON file."""
    with open(path) as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL file as list of dicts."""
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def load_metrics(metrics_path: Path) -> list[dict]:
    """Load vLLM metrics JSONL file."""
    return load_jsonl(metrics_path)


def load_transcript(transcript_path: Path) -> list[dict]:
    """Load PinchBench transcript JSONL file."""
    return load_jsonl(transcript_path)


def extract_transcript_stats(transcript: list[dict]) -> dict:
    """Extract statistics from a PinchBench transcript."""
    stats = {
        "total_messages": 0,
        "user_messages": 0,
        "assistant_messages": 0,
        "tool_calls": 0,
        "tool_results": 0,
        "thinking_blocks": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "tool_call_names": [],
    }

    for entry in transcript:
        entry_type = entry.get("type", "")

        if entry_type == "message":
            stats["total_messages"] += 1
            msg = entry.get("message", {})
            role = msg.get("role", "")

            if role == "user":
                stats["user_messages"] += 1
            elif role == "assistant":
                stats["assistant_messages"] += 1
                content = msg.get("content", [])

                for item in content if isinstance(content, list) else [content]:
                    if isinstance(item, dict):
                        item_type = item.get("type", "")
                        if item_type == "toolCall":
                            stats["tool_calls"] += 1
                            stats["tool_call_names"].append(item.get("name", "unknown"))
                        elif item_type == "thinking":
                            stats["thinking_blocks"] += 1
                        elif item_type == "text":
                            pass  # Regular text response

            # Extract usage if present
            usage = msg.get("usage", {})
            if usage:
                stats["input_tokens"] += usage.get("input_tokens", 0)
                stats["output_tokens"] += usage.get("output_tokens", 0)
                stats["cache_read_tokens"] += usage.get("cache_read_input_tokens", 0)
                stats["cache_write_tokens"] += usage.get("cache_write_input_tokens", 0)

        elif entry_type == "usage":
            # Standalone usage entry
            stats["input_tokens"] += entry.get("input_tokens", 0)
            stats["output_tokens"] += entry.get("output_tokens", 0)
            stats["cache_read_tokens"] += entry.get("cache_read_input_tokens", 0)
            stats["cache_write_tokens"] += entry.get("cache_write_input_tokens", 0)

    return stats


def compute_metrics_delta(metrics: list[dict], start_epoch: float, end_epoch: float) -> dict:
    """Compute metric deltas within a time window."""
    # Expand window slightly to ensure we capture start/end samples
    expanded_start = start_epoch - 1.0
    expanded_end = end_epoch + 1.0
    filtered = [m for m in metrics if expanded_start <= m.get("epoch", 0) <= expanded_end]

    if not filtered:
        return {}

    first = filtered[0]["metrics"]
    last = filtered[-1]["metrics"]

    # Compute deltas for counters
    delta = {}

    # Tokens from vLLM counters (more reliable than transcript)
    delta["prompt_tokens_delta"] = last.get("prompt_tokens_total", 0) - first.get("prompt_tokens_total", 0)
    delta["generation_tokens_delta"] = last.get("generation_tokens_total", 0) - first.get("generation_tokens_total", 0)
    delta["cached_tokens_delta"] = last.get("prompt_tokens_cached_total", 0) - first.get("prompt_tokens_cached_total", 0)

    # Non-cached input tokens = prompt_tokens - cached_tokens
    delta["non_cached_prompt_tokens"] = delta["prompt_tokens_delta"] - delta["cached_tokens_delta"]

    # Cache hit rate
    if delta["prompt_tokens_delta"] > 0:
        delta["cache_hit_rate"] = delta["cached_tokens_delta"] / delta["prompt_tokens_delta"]
    else:
        delta["cache_hit_rate"] = 0.0

    # Request count delta
    for reason in ["stop", "length", "abort", "error", "repetition"]:
        key = f"request_success_{reason}"
        first_val = first.get(key, 0)
        last_val = last.get(key, 0)
        d = last_val - first_val
        if d > 0:
            delta[f"requests_{reason}"] = d
    delta["requests_total"] = sum(delta.get(f"requests_{r}", 0) for r in ["stop", "length", "abort", "error", "repetition"])

    # Per-request averages
    if delta["requests_total"] > 0:
        delta["avg_prompt_tokens_per_request"] = delta["prompt_tokens_delta"] / delta["requests_total"]
        delta["avg_generation_tokens_per_request"] = delta["generation_tokens_delta"] / delta["requests_total"]
    else:
        delta["avg_prompt_tokens_per_request"] = 0
        delta["avg_generation_tokens_per_request"] = 0

    # Prefix cache hit rate
    prefix_queries_delta = last.get("prefix_cache_queries_total", 0) - first.get("prefix_cache_queries_total", 0)
    prefix_hits_delta = last.get("prefix_cache_hits_total", 0) - first.get("prefix_cache_hits_total", 0)
    if prefix_queries_delta > 0:
        delta["prefix_cache_hit_rate"] = prefix_hits_delta / prefix_queries_delta
    else:
        delta["prefix_cache_hit_rate"] = 0.0

    # Latency (histogram sums/counts)
    ttft_count_delta = last.get("ttft_seconds_count", 0) - first.get("ttft_seconds_count", 0)
    ttft_sum_delta = last.get("ttft_seconds_sum", 0) - first.get("ttft_seconds_sum", 0)
    if ttft_count_delta > 0:
        delta["avg_ttft_seconds"] = ttft_sum_delta / ttft_count_delta
    else:
        delta["avg_ttft_seconds"] = None

    decode_count_delta = last.get("decode_time_seconds_count", 0) - first.get("decode_time_seconds_count", 0)
    decode_sum_delta = last.get("decode_time_seconds_sum", 0) - first.get("decode_time_seconds_sum", 0)
    if decode_count_delta > 0:
        delta["avg_decode_time_seconds"] = decode_sum_delta / decode_count_delta
    else:
        delta["avg_decode_time_seconds"] = None

    itl_count_delta = last.get("itl_seconds_count", 0) - first.get("itl_seconds_count", 0)
    itl_sum_delta = last.get("itl_seconds_sum", 0) - first.get("itl_seconds_sum", 0)
    if itl_count_delta > 0:
        delta["avg_itl_seconds"] = itl_sum_delta / itl_count_delta
    else:
        delta["avg_itl_seconds"] = None

    e2e_count_delta = last.get("e2e_latency_seconds_count", 0) - first.get("e2e_latency_seconds_count", 0)
    e2e_sum_delta = last.get("e2e_latency_seconds_sum", 0) - first.get("e2e_latency_seconds_sum", 0)
    if e2e_count_delta > 0:
        delta["avg_e2e_latency_seconds"] = e2e_sum_delta / e2e_count_delta
    else:
        delta["avg_e2e_latency_seconds"] = None

    # Throughput
    duration = end_epoch - start_epoch
    if duration > 0:
        delta["output_tokens_per_second"] = delta["generation_tokens_delta"] / duration
        delta["prompt_tokens_per_second"] = delta["prompt_tokens_delta"] / duration
        delta["total_tokens_per_second"] = (delta["prompt_tokens_delta"] + delta["generation_tokens_delta"]) / duration
        delta["requests_per_second"] = delta["requests_total"] / duration
    else:
        delta["output_tokens_per_second"] = 0.0
        delta["prompt_tokens_per_second"] = 0.0
        delta["total_tokens_per_second"] = 0.0
        delta["requests_per_second"] = 0.0

    # Peak values (gauges)
    delta["peak_kv_cache_usage"] = max(m["metrics"].get("kv_cache_usage_perc", 0) for m in filtered)
    delta["peak_requests_running"] = max(int(m["metrics"].get("num_requests_running", 0)) for m in filtered)
    delta["peak_requests_waiting"] = max(int(m["metrics"].get("num_requests_waiting", 0)) for m in filtered)

    delta["metrics_samples"] = len(filtered)

    return delta


def analyze_run(results_dir: Path, run_id: str) -> dict:
    """Analyze a single PinchBench run."""

    # Define common paths
    metrics_jsonl = results_dir / f"{run_id}_vllm_metrics.jsonl"
    metadata_json = results_dir / f"{run_id}_metadata.json"
    pb_log = results_dir / f"{run_id}_pinchbench.log"

    # Load metrics early for timestamp reference
    metrics = load_metrics(metrics_jsonl) if metrics_jsonl.exists() else []
    run_start_epoch = metrics[0]["epoch"] if metrics else 0
    run_end_epoch = metrics[-1]["epoch"] if metrics else 0

    # Find PinchBench results JSON
    results_json = None

    # First try: parse from pinchbench log to find the sequential results file
    if pb_log.exists():
        with open(pb_log) as f:
            for line in f:
                if "Saved results to" in line:
                    path = line.split("Saved results to")[-1].strip()
                    results_json = Path(path)
                    break

    # Second try: look for sequential numbered files
    if not results_json or not results_json.exists():
        for f in sorted(results_dir.glob("*_gpt-oss-120b.json")):
            if f.stat().st_mtime >= run_start_epoch:
                results_json = f
                break

    # Third try: look for any results JSON with run_id
    if not results_json or not results_json.exists():
        for f in results_dir.iterdir():
            if f.name.startswith(run_id) and f.name.endswith(".json") and "metadata" not in f.name and "metrics" not in f.name:
                results_json = f
                break

    if not results_json or not results_json.exists():
        raise FileNotFoundError(f"No PinchBench results JSON found for run {run_id} in {results_dir}")

    # Load data
    results = load_json(results_json)
    metadata = load_json(metadata_json) if metadata_json.exists() else {}

    # Find transcripts dir - could be named with run_id or sequential number
    transcripts_dir = results_dir / f"{run_id}_transcripts"
    pb_run_id = results.get("run_id", "")
    if not transcripts_dir.exists() and pb_run_id:
        transcripts_dir = results_dir / f"{pb_run_id}_transcripts"

    # Analyze each task
    task_analyses = []

    for task_result in results.get("tasks", []):
        task_id = task_result.get("task_id", "unknown")
        grading = task_result.get("grading", {})
        grade_runs = grading.get("runs", [{}])
        first_run = grade_runs[0] if grade_runs else {}
        score = first_run.get("score", 0.0)
        max_score = first_run.get("max_score", 1.0)
        execution_time = task_result.get("execution_time", 0.0)
        frontmatter = task_result.get("frontmatter", {})

        # Load transcript
        transcript_path = transcripts_dir / f"{task_id}.jsonl"
        transcript = load_transcript(transcript_path) if transcript_path.exists() else []

        # Extract transcript stats
        transcript_stats = extract_transcript_stats(transcript)

        # Compute metrics delta (approximate - use full run window since we don't have per-task timestamps)
        # For more accurate analysis, we'd need task start/end times from PinchBench
        metrics_delta = {}
        if metrics and run_start_epoch and run_end_epoch:
            # Use execution_time to estimate task window
            # This is approximate - assumes sequential task execution
            metrics_delta = compute_metrics_delta(metrics, run_start_epoch, run_end_epoch)

        task_analysis = {
            "task_id": task_id,
            "task_name": frontmatter.get("name", task_id),
            "category": frontmatter.get("category", "unknown"),
            "score": score,
            "max_score": max_score,
            "score_percent": f"{score * 100 / max_score:.1f}%" if max_score > 0 else "N/A",
            "execution_time_seconds": execution_time,
            "grading_type": first_run.get("grading_type", frontmatter.get("grading_type", "unknown")),
            "transcript_stats": transcript_stats,
            "vllm_metrics": metrics_delta,
        }

        task_analyses.append(task_analysis)

    # Compute aggregate stats
    aggregate = {
        "total_tasks": len(task_analyses),
        "total_score": sum(t["score"] for t in task_analyses),
        "max_possible_score": sum(t["max_score"] for t in task_analyses),
        "average_score": sum(t["score"] for t in task_analyses) / len(task_analyses) if task_analyses else 0,
        "total_execution_time": sum(t["execution_time_seconds"] for t in task_analyses),
        "total_input_tokens": sum(t["transcript_stats"]["input_tokens"] for t in task_analyses),
        "total_output_tokens": sum(t["transcript_stats"]["output_tokens"] for t in task_analyses),
        "total_tool_calls": sum(t["transcript_stats"]["tool_calls"] for t in task_analyses),
    }

    if aggregate["max_possible_score"] > 0:
        aggregate["overall_score_percent"] = aggregate["total_score"] / aggregate["max_possible_score"] * 100
    else:
        aggregate["overall_score_percent"] = 0.0

    # Category breakdown
    categories = {}
    for task in task_analyses:
        cat = task["category"]
        if cat not in categories:
            categories[cat] = {"tasks": [], "total_score": 0, "max_score": 0}
        categories[cat]["tasks"].append(task["task_id"])
        categories[cat]["total_score"] += task["score"]
        categories[cat]["max_score"] += task["max_score"]

    for cat in categories:
        if categories[cat]["max_score"] > 0:
            categories[cat]["score_percent"] = categories[cat]["total_score"] / categories[cat]["max_score"] * 100
        else:
            categories[cat]["score_percent"] = 0.0

    return {
        "run_id": run_id,
        "model": results.get("model", "unknown"),
        "suite": results.get("suite", "unknown"),
        "metadata": metadata,
        "aggregate": aggregate,
        "categories": categories,
        "tasks": task_analyses,
    }


def print_report(analysis: dict):
    """Print a human-readable analysis report."""
    print("=" * 80)
    print("📊 PINCHBENCH ANALYSIS REPORT")
    print("=" * 80)
    print()

    print(f"Run ID: {analysis['run_id']}")
    print(f"Model: {analysis['model']}")
    print(f"Suite: {analysis['suite']}")
    print()

    # Aggregate
    agg = analysis["aggregate"]
    print("-" * 80)
    print("📈 AGGREGATE STATISTICS")
    print("-" * 80)
    print(f"  Overall Score: {agg['overall_score_percent']:.1f}% ({agg['total_score']:.1f}/{agg['max_possible_score']:.1f})")
    print(f"  Total Tasks: {agg['total_tasks']}")
    print(f"  Total Execution Time: {agg['total_execution_time']:.1f}s")
    print(f"  Total Input Tokens: {agg['total_input_tokens']:,}")
    print(f"  Total Output Tokens: {agg['total_output_tokens']:,}")
    print(f"  Total Tool Calls: {agg['total_tool_calls']}")
    if agg['total_execution_time'] > 0 and (agg['total_input_tokens'] + agg['total_output_tokens']) > 0:
        total_tok = agg['total_input_tokens'] + agg['total_output_tokens']
        print(f"  Throughput: {total_tok / agg['total_execution_time']:.1f} tok/s (transcript)")
    print()

    # Per-task breakdown
    print("-" * 80)
    print("📋 PER-TASK BREAKDOWN")
    print("-" * 80)
    print(f"{'Task ID':<35} {'Score':>8} {'Time':>10} {'In Tok':>10} {'Out Tok':>10} {'Tools':>7}")
    print("-" * 80)
    for task in analysis["tasks"]:
        ts = task["transcript_stats"]
        print(f"{task['task_id']:<35} {task['score_percent']:>8} {task['execution_time_seconds']:>10.1f}s {ts['input_tokens']:>10,} {ts['output_tokens']:>10,} {ts['tool_calls']:>7}")
    print()

    # vLLM metrics summary (if available) - use server-side counters as primary source
    if analysis["tasks"] and analysis["tasks"][0].get("vllm_metrics"):
        print("-" * 80)
        print("vLLM SERVER-SIDE TOKEN METRICS (from Prometheus counters)")
        print("-" * 80)
        total_prompt = sum(t["vllm_metrics"].get("prompt_tokens_delta", 0) for t in analysis["tasks"])
        total_gen = sum(t["vllm_metrics"].get("generation_tokens_delta", 0) for t in analysis["tasks"])
        total_cached = sum(t["vllm_metrics"].get("cached_tokens_delta", 0) for t in analysis["tasks"])
        total_requests = sum(t["vllm_metrics"].get("requests_total", 0) for t in analysis["tasks"])

        print(f"  Total Prompt Tokens (vLLM): {total_prompt:,}")
        print(f"  Total Generation Tokens (vLLM): {total_gen:,}")
        print(f"  Total Cached Tokens (vLLM): {total_cached:,}")
        if total_prompt > 0:
            print(f"  Cache Hit Rate (vLLM): {total_cached / total_prompt * 100:.1f}%")
        print(f"  Total Requests (vLLM): {total_requests}")

        avg_ttft = None
        ttft_values = [t["vllm_metrics"].get("avg_ttft_seconds") for t in analysis["tasks"] if t["vllm_metrics"].get("avg_ttft_seconds")]
        if ttft_values:
            avg_ttft = sum(ttft_values) / len(ttft_values)

        avg_itl = None
        itl_values = [t["vllm_metrics"].get("avg_itl_seconds") for t in analysis["tasks"] if t["vllm_metrics"].get("avg_itl_seconds")]
        if itl_values:
            avg_itl = sum(itl_values) / len(itl_values)

        peak_kv = max((t["vllm_metrics"].get("peak_kv_cache_usage", 0) for t in analysis["tasks"]), default=0)

        print(f"  Avg TTFT: {avg_ttft:.3f}s" if avg_ttft else "  Avg TTFT: N/A")
        print(f"  Avg Inter-Token Latency: {avg_itl*1000:.1f}ms" if avg_itl else "  Avg Inter-Token Latency: N/A")
        print(f"  Peak KV Cache Usage: {peak_kv*100:.1f}%")
        print()

        # Throughput summary
        total_duration = sum(t.get("execution_time_seconds", 0) for t in analysis["tasks"])
        if total_duration > 0:
            print("-" * 80)
            print("THROUGHPUT METRICS")
            print("-" * 80)
            print(f"  Total Duration: {total_duration:.1f}s")
            print(f"  Output Tokens/sec: {total_gen / total_duration:.1f}")
            print(f"  Prompt Tokens/sec: {total_prompt / total_duration:.1f}")
            print(f"  Total Tokens/sec: {(total_prompt + total_gen) / total_duration:.1f}")
            print(f"  Requests/sec: {total_requests / total_duration:.2f}")
            print()

        # Per-task vLLM token breakdown
        print("-" * 80)
        print("PER-TASK vLLM TOKEN BREAKDOWN")
        print("-" * 80)
        print(f"{'Task ID':<30} {'Prompt':>8} {'Gen':>8} {'Cached':>8} {'Cache%':>7} {'Reqs':>5} {'TTFT':>7} {'Tok/s':>7}")
        print("-" * 80)
        for task in analysis["tasks"]:
            vm = task["vllm_metrics"]
            pt = vm.get("prompt_tokens_delta", 0)
            gt = vm.get("generation_tokens_delta", 0)
            ct = vm.get("cached_tokens_delta", 0)
            cr = vm.get("cache_hit_rate", 0) * 100
            rq = vm.get("requests_total", 0)
            ttft = vm.get("avg_ttft_seconds")
            ttft_str = f"{ttft:.2f}s" if ttft else "N/A"
            duration = task.get("execution_time_seconds", 0)
            tps = (pt + gt) / duration if duration > 0 else 0
            task_id_short = task['task_id'][:28] if len(task['task_id']) > 30 else task['task_id']
            print(f"{task_id_short:<30} {pt:>8,} {gt:>8,} {ct:>8,} {cr:>6.1f}% {rq:>5} {ttft_str:>7} {tps:>7.1f}")
        print()

    # Category breakdown
    print("-" * 80)
    print("📊 CATEGORY BREAKDOWN")
    print("-" * 80)
    print(f"{'Category':<20} {'Score':>10} {'Tasks':>10}")
    print("-" * 80)
    for cat, data in sorted(analysis["categories"].items()):
        print(f"{cat:<20} {data['score_percent']:>9.1f}% {len(data['tasks']):>10}")
    print()

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Analyze PinchBench results with vLLM metrics")
    parser.add_argument("--run-dir", help="Directory containing run files (auto-detect run ID)")
    parser.add_argument("--results-dir", help="Results directory (requires --run-id)")
    parser.add_argument("--run-id", help="Run ID to analyze")
    parser.add_argument("--output-json", help="Save analysis to JSON file")
    parser.add_argument("--quiet", action="store_true", help="Only output JSON, no printed report")

    args = parser.parse_args()

    # Determine paths
    if args.run_dir:
        run_dir = Path(args.run_dir)
        results_dir = run_dir.parent
        # Extract run_id from metadata or filename
        metadata_path = list(run_dir.glob("*_metadata.json"))
        if metadata_path:
            run_id = metadata_path[0].stem.replace("_metadata", "")
        else:
            # Try to find metrics file
            metrics_path = list(run_dir.glob("*_vllm_metrics.jsonl"))
            if metrics_path:
                run_id = metrics_path[0].stem.replace("_vllm_metrics", "")
            else:
                print("Error: Could not determine run ID from directory", file=sys.stderr)
                sys.exit(1)
    elif args.results_dir and args.run_id:
        results_dir = Path(args.results_dir)
        run_id = args.run_id
    else:
        print("Error: Specify either --run-dir or both --results-dir and --run-id", file=sys.stderr)
        sys.exit(1)

    # Run analysis
    try:
        analysis = analyze_run(results_dir, run_id)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Output
    if not args.quiet:
        print_report(analysis)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(analysis, f, indent=2)
        print(f"Analysis saved to: {args.output_json}")

    return analysis


if __name__ == "__main__":
    main()