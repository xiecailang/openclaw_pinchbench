#!/usr/bin/env python3
"""
PinchBench Task Trace Extractor

Extracts detailed per-call traces from PinchBench transcripts.
Each line in the output represents one call (LLM inference, tool call, or user input).

Usage:
    python extract_trace.py --results-dir results --run-id run_20260408_172031
    python extract_trace.py --transcript results/0002_transcripts/task_00_sanity.jsonl
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def truncate(s: str, max_len: int = 200) -> str:
    """Truncate string with ellipsis."""
    s = s.replace("\n", "\\n").replace("\r", "")
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


def ts_to_str(ts) -> str:
    """Convert timestamp to human-readable string."""
    if isinstance(ts, (int, float)):
        # Auto-detect milliseconds (timestamps > 1e12 are likely ms)
        if ts > 1e12:
            ts = ts / 1000.0
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    return str(ts)


def extract_trace(transcript: list[dict]) -> list[dict]:
    """Extract detailed call-level trace from transcript entries."""
    trace = []
    prev_epoch = None

    for i, entry in enumerate(transcript):
        entry_type = entry.get("type", "")
        entry_ts = entry.get("timestamp", "")

        # Parse entry timestamp to epoch for duration calculation
        entry_epoch = None
        if isinstance(entry_ts, str) and entry_ts:
            try:
                dt = datetime.fromisoformat(entry_ts.replace("Z", "+00:00"))
                entry_epoch = dt.timestamp()
            except ValueError:
                pass

        if entry_type != "message":
            continue

        msg = entry.get("message", {})
        role = msg.get("role", "")
        msg_ts_raw = msg.get("timestamp", 0)
        # Normalize to seconds
        msg_ts = msg_ts_raw / 1000.0 if isinstance(msg_ts_raw, (int, float)) and msg_ts_raw > 1e12 else msg_ts_raw
        usage = msg.get("usage", {})
        model = msg.get("model", "")
        api = msg.get("api", "")
        provider = msg.get("provider", "")
        stop_reason = msg.get("stopReason", "")
        response_id = msg.get("responseId", "")

        # Calculate duration from previous message
        duration_s = None
        if prev_epoch and msg_ts:
            duration_s = round(msg_ts - prev_epoch, 3)

        # ---- USER MESSAGE ----
        if role == "user":
            content = msg.get("content", [])
            text = ""
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text = item.get("text", "")
            elif isinstance(content, str):
                text = content

            trace.append({
                "seq": len(trace) + 1,
                "call_type": "user_input",
                "timestamp": ts_to_str(msg_ts) if msg_ts else entry_ts,
                "epoch": msg_ts,
                "duration_s": duration_s,
                "input_tokens": None,
                "output_tokens": None,
                "cache_read_tokens": None,
                "cache_write_tokens": None,
                "content_preview": truncate(text, 300),
                "model": None,
                "stop_reason": None,
                "tool_name": None,
                "is_sub_agent": False,
                "details": {},
            })
            prev_epoch = msg_ts

        # ---- ASSISTANT MESSAGE (LLM call) ----
        elif role == "assistant":
            content = msg.get("content", [])
            thinking_text = ""
            text_output = ""
            tool_calls = []
            is_sub_agent = False

            for item in content if isinstance(content, list) else []:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type", "")

                if item_type == "thinking":
                    thinking_text = item.get("thinking", "")
                elif item_type == "text":
                    text_output = item.get("text", "")
                elif item_type == "toolCall":
                    tool_calls.append({
                        "id": item.get("id", ""),
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", {}),
                    })
                    # Detect sub-agent
                    if item.get("name", "") in ("agent", "delegate", "spawn"):
                        is_sub_agent = True

            # Build content preview
            preview_parts = []
            if thinking_text:
                preview_parts.append(f"[thinking] {truncate(thinking_text, 150)}")
            if text_output:
                preview_parts.append(f"[text] {truncate(text_output, 200)}")
            for tc in tool_calls:
                args_str = truncate(json.dumps(tc["arguments"], ensure_ascii=False), 100)
                preview_parts.append(f"[tool:{tc['name']}] {args_str}")

            trace.append({
                "seq": len(trace) + 1,
                "call_type": "llm_response",
                "timestamp": ts_to_str(msg_ts) if msg_ts else entry_ts,
                "epoch": msg_ts,
                "duration_s": duration_s,
                "input_tokens": usage.get("input", 0) or usage.get("input_tokens", 0) or None,
                "output_tokens": usage.get("output", 0) or usage.get("output_tokens", 0) or None,
                "cache_read_tokens": usage.get("cacheRead", 0) or usage.get("cache_read_input_tokens", 0) or None,
                "cache_write_tokens": usage.get("cacheWrite", 0) or usage.get("cache_write_input_tokens", 0) or None,
                "content_preview": " | ".join(preview_parts) if preview_parts else "(empty)",
                "model": model,
                "stop_reason": stop_reason,
                "tool_name": ", ".join(tc["name"] for tc in tool_calls) if tool_calls else None,
                "is_sub_agent": is_sub_agent,
                "details": {
                    "response_id": response_id,
                    "provider": provider,
                    "api": api,
                    "thinking_length": len(thinking_text),
                    "text_output_length": len(text_output),
                    "tool_calls": tool_calls,
                    "thinking_preview": truncate(thinking_text, 500) if thinking_text else None,
                    "text_preview": truncate(text_output, 500) if text_output else None,
                },
            })
            prev_epoch = msg_ts

        # ---- TOOL RESULT ----
        elif role == "toolResult":
            tool_name = msg.get("toolName", "")
            tool_call_id = msg.get("toolCallId", "")
            is_error = msg.get("isError", False)
            content = msg.get("content", [])
            details_info = msg.get("details", {})

            text = ""
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text = item.get("text", "")
            elif isinstance(content, str):
                text = content

            trace.append({
                "seq": len(trace) + 1,
                "call_type": "tool_result",
                "timestamp": ts_to_str(msg_ts) if msg_ts else entry_ts,
                "epoch": msg_ts,
                "duration_s": duration_s,
                "input_tokens": None,
                "output_tokens": None,
                "cache_read_tokens": None,
                "cache_write_tokens": None,
                "content_preview": truncate(text, 300),
                "model": None,
                "stop_reason": None,
                "tool_name": tool_name,
                "is_sub_agent": False,
                "details": {
                    "tool_call_id": tool_call_id,
                    "is_error": is_error,
                    "result_length": len(text),
                    "approval_status": details_info.get("status"),
                    "command": details_info.get("command"),
                },
            })
            prev_epoch = msg_ts

    return trace


def print_trace_table(trace: list[dict]):
    """Print a human-readable trace table."""
    print("=" * 160)
    print(f"{'#':>3} {'Type':<14} {'Time':>14} {'Dur(s)':>8} {'InTok':>8} {'OutTok':>8} {'CacheR':>8} {'Tool':<14} {'Stop':>8} {'Sub':>4} {'Content / Preview'}")
    print("-" * 160)
    for t in trace:
        dur = f"{t['duration_s']:.2f}" if t['duration_s'] is not None else "-"
        in_tok = str(t['input_tokens']) if t['input_tokens'] is not None else "-"
        out_tok = str(t['output_tokens']) if t['output_tokens'] is not None else "-"
        cache_r = str(t['cache_read_tokens']) if t['cache_read_tokens'] is not None else "-"
        tool = t['tool_name'] or "-"
        stop = t['stop_reason'] or "-"
        sub = "Y" if t['is_sub_agent'] else "-"
        preview = t['content_preview']

        print(f"{t['seq']:>3} {t['call_type']:<14} {t['timestamp']:>14} {dur:>8} {in_tok:>8} {out_tok:>8} {cache_r:>8} {tool:<14} {stop:>8} {sub:>4} {preview}")

    print("-" * 160)
    print(f"Total calls: {len(trace)}")
    llm_calls = [t for t in trace if t['call_type'] == 'llm_response']
    tool_results = [t for t in trace if t['call_type'] == 'tool_result']
    user_inputs = [t for t in trace if t['call_type'] == 'user_input']
    print(f"  User inputs: {len(user_inputs)}, LLM responses: {len(llm_calls)}, Tool results: {len(tool_results)}")

    # Print detailed view for each call
    print()
    print("=" * 160)
    print("DETAILED CALL VIEW")
    print("=" * 160)
    for t in trace:
        print(f"\n{'─' * 80}")
        print(f"#{t['seq']} [{t['call_type'].upper()}] @ {t['timestamp']}")
        if t['duration_s'] is not None:
            print(f"  Duration: {t['duration_s']:.3f}s")
        if t['model']:
            print(f"  Model: {t['model']}")
        if t['input_tokens'] is not None:
            print(f"  Input Tokens: {t['input_tokens']}")
        if t['output_tokens'] is not None:
            print(f"  Output Tokens: {t['output_tokens']}")
        if t['cache_read_tokens'] is not None:
            print(f"  Cache Read Tokens: {t['cache_read_tokens']}")
        if t['cache_write_tokens'] is not None:
            print(f"  Cache Write Tokens: {t['cache_write_tokens']}")
        if t['stop_reason']:
            print(f"  Stop Reason: {t['stop_reason']}")
        if t['tool_name']:
            print(f"  Tool: {t['tool_name']}")
        if t['is_sub_agent']:
            print(f"  ⚠ Sub-agent call")

        details = t.get('details', {})
        if t['call_type'] == 'llm_response':
            if details.get('thinking_preview'):
                print(f"  Thinking: {details['thinking_preview']}")
            if details.get('text_preview'):
                print(f"  Text Output: {details['text_preview']}")
            if details.get('tool_calls'):
                for tc in details['tool_calls']:
                    args_str = json.dumps(tc['arguments'], ensure_ascii=False, indent=2)
                    if len(args_str) > 300:
                        args_str = args_str[:300] + "..."
                    print(f"  Tool Call: {tc['name']}({args_str})")
        elif t['call_type'] == 'tool_result':
            if details.get('command'):
                print(f"  Command: {details['command']}")
            if details.get('approval_status'):
                print(f"  Approval: {details['approval_status']}")
            if details.get('is_error'):
                print(f"  Error: Yes")
            print(f"  Result ({details.get('result_length', 0)} chars): {t['content_preview']}")
        elif t['call_type'] == 'user_input':
            print(f"  Input: {t['content_preview']}")


def main():
    parser = argparse.ArgumentParser(description="Extract detailed task traces from PinchBench transcripts")
    parser.add_argument("--transcript", help="Direct path to a transcript JSONL file")
    parser.add_argument("--results-dir", help="Results directory")
    parser.add_argument("--run-id", help="Run ID")
    parser.add_argument("--task-id", help="Specific task ID to trace (default: first task found)")
    parser.add_argument("--output-json", help="Save trace to JSON file")
    parser.add_argument("--table-only", action="store_true", help="Only print summary table, no details")

    args = parser.parse_args()

    # Find transcript
    if args.transcript:
        transcript_path = Path(args.transcript)
    elif args.results_dir:
        results_dir = Path(args.results_dir)

        # Find transcript dir
        transcript_dir = None
        if args.run_id:
            candidate = results_dir / f"{args.run_id}_transcripts"
            if candidate.exists():
                transcript_dir = candidate

        if not transcript_dir:
            # Try sequential numbered dirs
            for d in sorted(results_dir.glob("*_transcripts")):
                transcript_dir = d
                break

        if not transcript_dir:
            print("Error: No transcripts directory found", file=sys.stderr)
            sys.exit(1)

        # Find specific task transcript
        if args.task_id:
            transcript_path = transcript_dir / f"{args.task_id}.jsonl"
        else:
            # Use first transcript found
            jsonl_files = sorted(transcript_dir.glob("*.jsonl"))
            if not jsonl_files:
                print(f"Error: No transcript files in {transcript_dir}", file=sys.stderr)
                sys.exit(1)
            transcript_path = jsonl_files[0]
    else:
        print("Error: Specify --transcript or --results-dir", file=sys.stderr)
        sys.exit(1)

    if not transcript_path.exists():
        print(f"Error: Transcript not found: {transcript_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Tracing: {transcript_path.name}")
    print()

    # Load and trace
    with open(transcript_path) as f:
        transcript = [json.loads(line) for line in f if line.strip()]

    trace = extract_trace(transcript)

    # Print table
    print_trace_table(trace) if not args.table_only else print_trace_table.__wrapped__(trace)

    # Save JSON
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "source": str(transcript_path),
                "total_calls": len(trace),
                "trace": trace,
            }, f, indent=2, ensure_ascii=False)
        print(f"\nTrace saved to: {args.output_json}")


if __name__ == "__main__":
    main()