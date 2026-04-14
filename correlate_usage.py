#!/usr/bin/env python3
"""
Correlate per-request usage data from the usage proxy with PinchBench transcripts.

The usage proxy captures per-request token counts from vLLM responses.
This script matches those to transcript entries by timestamp proximity.

Usage:
    python correlate_usage.py --results-dir results --run-id run_20260408_172031
    python correlate_usage.py --usage results/usage.jsonl --transcript results/transcripts/task.jsonl
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def load_jsonl(path: Path) -> list[dict]:
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def correlate_usage(usage_entries: list[dict], transcript: list[dict]) -> list[dict]:
    """Match usage proxy entries to transcript assistant messages by timestamp proximity."""
    # Extract assistant message timestamps from transcript
    assistant_msgs = []
    for i, entry in enumerate(transcript):
        if entry.get("type") != "message":
            continue
        msg = entry.get("message", {})
        if msg.get("role") == "assistant":
            ts = msg.get("timestamp", 0)
            # Normalize to seconds
            if isinstance(ts, (int, float)) and ts > 1e12:
                ts = ts / 1000.0
            assistant_msgs.append({
                "index": i,
                "epoch": ts,
                "usage": msg.get("usage", {}),
                "stop_reason": msg.get("stopReason", ""),
                "tool_name": None,
                "content_blocks": [],
            })
            # Extract tool calls for context
            for item in msg.get("content", []):
                if isinstance(item, dict):
                    if item.get("type") == "toolCall":
                        assistant_msgs[-1]["content_blocks"].append(f"tool:{item.get('name', '?')}")
                    elif item.get("type") == "text":
                        text = item.get("text", "")[:50]
                        assistant_msgs[-1]["content_blocks"].append(f"text:{text}")

    if not assistant_msgs or not usage_entries:
        return []

    # Sort usage entries by epoch_ms
    usage_sorted = sorted(usage_entries, key=lambda x: x.get("epoch_ms", 0))

    # Match each assistant message to the closest usage entry
    correlations = []
    used_usage_indices = set()

    for msg in assistant_msgs:
        msg_epoch = msg["epoch"]
        if not msg_epoch:
            correlations.append({
                "transcript_index": msg["index"],
                "stop_reason": msg["stop_reason"],
                "content": " | ".join(msg["content_blocks"]),
                "proxy_usage": None,
                "original_usage": msg["usage"],
                "match_method": "no_timestamp",
            })
            continue

        # Find closest usage entry by timestamp
        best_idx = None
        best_diff = float("inf")

        for j, usage in enumerate(usage_sorted):
            if j in used_usage_indices:
                continue
            usage_epoch = usage.get("epoch_ms", 0) / 1000.0
            diff = abs(usage_epoch - msg_epoch)
            if diff < best_diff:
                best_diff = diff
                best_idx = j

        # Accept match if within 30 seconds
        if best_idx is not None and best_diff < 30.0:
            used_usage_indices.add(best_idx)
            usage = usage_sorted[best_idx]
            correlations.append({
                "transcript_index": msg["index"],
                "stop_reason": msg["stop_reason"],
                "content": " | ".join(msg["content_blocks"]),
                "proxy_usage": {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                    "cached_tokens": usage.get("cached_tokens", 0),
                    "duration_ms": usage.get("duration_ms", 0),
                },
                "original_usage": msg["usage"],
                "match_method": f"timestamp_proximity ({best_diff:.1f}s)",
            })
        else:
            correlations.append({
                "transcript_index": msg["index"],
                "stop_reason": msg["stop_reason"],
                "content": " | ".join(msg["content_blocks"]),
                "proxy_usage": None,
                "original_usage": msg["usage"],
                "match_method": f"no_match (closest={best_diff:.1f}s)" if best_idx is not None else "no_usage_entries",
            })

    return correlations


def print_correlation_report(correlations: list[dict]):
    """Print a human-readable correlation report."""
    print("=" * 100)
    print("USAGE CORRELATION REPORT")
    print("=" * 100)
    print()
    print(f"{'#':>3} {'Stop':>8} {'Prompt':>8} {'Compl':>8} {'Total':>8} {'Cached':>8} {'Dur(ms)':>8} {'Method':<25} {'Content'}")
    print("-" * 100)

    total_prompt = 0
    total_completion = 0
    total_cached = 0
    matched = 0
    unmatched = 0

    for i, c in enumerate(correlations):
        proxy = c.get("proxy_usage")
        if proxy:
            prompt = proxy["prompt_tokens"]
            completion = proxy["completion_tokens"]
            total = proxy["total_tokens"]
            cached = proxy.get("cached_tokens", 0)
            duration = proxy.get("duration_ms", 0)
            total_prompt += prompt
            total_completion += completion
            total_cached += cached
            matched += 1
            print(f"{i+1:>3} {c['stop_reason']:>8} {prompt:>8} {completion:>8} {total:>8} {cached:>8} {duration:>8} {c['match_method']:<25} {c['content'][:40]}")
        else:
            unmatched += 1
            print(f"{i+1:>3} {c['stop_reason']:>8} {'-':>8} {'-':>8} {'-':>8} {'-':>8} {'-':>8} {c['match_method']:<25} {c['content'][:40]}")

    print("-" * 100)
    print(f"Matched: {matched}, Unmatched: {unmatched}")
    print(f"Total prompt tokens: {total_prompt:,}")
    print(f"Total completion tokens: {total_completion:,}")
    print(f"Total cached tokens: {total_cached:,}")
    print(f"Cache hit rate: {total_cached / total_prompt * 100:.1f}%" if total_prompt > 0 else "Cache hit rate: N/A")
    print()


def main():
    parser = argparse.ArgumentParser(description="Correlate per-request usage with transcript entries")
    parser.add_argument("--results-dir", help="Results directory")
    parser.add_argument("--run-id", help="Run ID")
    parser.add_argument("--usage", help="Direct path to usage proxy JSONL")
    parser.add_argument("--transcript", help="Direct path to transcript JSONL")
    parser.add_argument("--output-json", help="Save correlation to JSON file")
    parser.add_argument("--update-transcript", action="store_true",
                        help="Update transcript with proxy usage data")

    args = parser.parse_args()

    # Find files
    if args.usage:
        usage_path = Path(args.usage)
    elif args.results_dir and args.run_id:
        usage_path = Path(args.results_dir) / f"{args.run_id}_usage.jsonl"
    else:
        # Try to find latest usage file
        results_dir = Path(args.results_dir) if args.results_dir else Path("results")
        usage_files = sorted(results_dir.glob("*_usage.jsonl"))
        if not usage_files:
            print("Error: No usage files found", file=sys.stderr)
            sys.exit(1)
        usage_path = usage_files[-1]

    if args.transcript:
        transcript_path = Path(args.transcript)
    elif args.results_dir and args.run_id:
        # Find transcript dir
        results_dir = Path(args.results_dir)
        transcript_dir = results_dir / f"{args.run_id}_transcripts"
        if not transcript_dir.exists():
            # Try sequential numbered dirs
            for d in sorted(results_dir.glob("*_transcripts")):
                transcript_dir = d
                break
        jsonl_files = sorted(transcript_dir.glob("*.jsonl"))
        if not jsonl_files:
            print(f"Error: No transcript files found", file=sys.stderr)
            sys.exit(1)
        transcript_path = jsonl_files[0]
    else:
        print("Error: Specify --transcript or --results-dir and --run-id", file=sys.stderr)
        sys.exit(1)

    if not usage_path.exists():
        print(f"Error: Usage file not found: {usage_path}", file=sys.stderr)
        sys.exit(1)
    if not transcript_path.exists():
        print(f"Error: Transcript file not found: {transcript_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Usage data: {usage_path}")
    print(f"Transcript: {transcript_path}")
    print()

    # Load data
    usage_entries = load_jsonl(usage_path)
    transcript = load_jsonl(transcript_path)

    print(f"Usage entries: {len(usage_entries)}")
    print(f"Transcript entries: {len(transcript)}")
    print()

    # Correlate
    correlations = correlate_usage(usage_entries, transcript)

    # Print report
    print_correlation_report(correlations)

    # Save JSON
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "usage_file": str(usage_path),
                "transcript_file": str(transcript_path),
                "total_usage_entries": len(usage_entries),
                "total_assistant_messages": len(correlations),
                "correlations": correlations,
            }, f, indent=2, ensure_ascii=False)
        print(f"Correlation saved to: {args.output_json}")

    # Update transcript with proxy usage
    if args.update_transcript:
        for c in correlations:
            if c["proxy_usage"]:
                idx = c["transcript_index"]
                proxy = c["proxy_usage"]
                msg = transcript[idx]["message"]
                msg["usage"] = {
                    "input": proxy["prompt_tokens"] - proxy.get("cached_tokens", 0),
                    "output": proxy["completion_tokens"],
                    "cacheRead": proxy.get("cached_tokens", 0),
                    "cacheWrite": 0,
                    "totalTokens": proxy["total_tokens"],
                    "cost": msg.get("usage", {}).get("cost", {
                        "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0
                    }),
                }
                # Also add proxy metadata
                msg["usageProxy"] = {
                    "promptTokens": proxy["prompt_tokens"],
                    "completionTokens": proxy["completion_tokens"],
                    "cachedTokens": proxy.get("cached_tokens", 0),
                    "durationMs": proxy.get("duration_ms", 0),
                }

        # Write updated transcript
        with open(transcript_path, "w") as f:
            for entry in transcript:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"Updated transcript saved to: {transcript_path}")


if __name__ == "__main__":
    main()
