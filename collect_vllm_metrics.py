#!/usr/bin/env python3
"""
vLLM Metrics Collector

Collects metrics from vLLM's /metrics endpoint every second and saves to JSONL.
Designed to run alongside PinchBench benchmarks.

Usage:
    python collect_vllm_metrics.py --output-dir DIR --run-id ID [--interval SECONDS] [--duration SECONDS]

Signals:
    SIGTERM: Gracefully flush and exit
"""

import argparse
import json
import os
import re
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Any

try:
    import requests
except ImportError:
    print("Error: requests library required. Install with: pip install requests")
    sys.exit(1)

# Metrics to collect (prometheus metric name -> output key)
METRICS_TO_COLLECT = {
    # KV Cache
    "vllm:kv_cache_usage_perc": "kv_cache_usage_perc",
    "vllm:prefix_cache_hits_total": "prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total": "prefix_cache_queries_total",
    "vllm:prompt_tokens_cached_total": "prompt_tokens_cached_total",

    # Tokens
    "vllm:prompt_tokens_total": "prompt_tokens_total",
    "vllm:generation_tokens_total": "generation_tokens_total",

    # Requests
    "vllm:num_requests_running": "num_requests_running",
    "vllm:num_requests_waiting": "num_requests_waiting",
    "vllm:request_success_total": "request_success_total",

    # Latency histograms (we collect _sum and _count)
    "vllm:time_to_first_token_seconds_sum": "ttft_seconds_sum",
    "vllm:time_to_first_token_seconds_count": "ttft_seconds_count",
    "vllm:request_decode_time_seconds_sum": "decode_time_seconds_sum",
    "vllm:request_decode_time_seconds_count": "decode_time_seconds_count",
    "vllm:inter_token_latency_seconds_sum": "itl_seconds_sum",
    "vllm:inter_token_latency_seconds_count": "itl_seconds_count",
    "vllm:e2e_request_latency_seconds_sum": "e2e_latency_seconds_sum",
    "vllm:e2e_request_latency_seconds_count": "e2e_latency_seconds_count",
    "vllm:request_prefill_time_seconds_sum": "prefill_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count": "prefill_time_seconds_count",
    "vllm:request_queue_time_seconds_sum": "queue_time_seconds_sum",
    "vllm:request_queue_time_seconds_count": "queue_time_seconds_count",

    # GPU
    "vllm:estimated_flops_per_gpu_total": "gpu_flops_total",
    "vllm:estimated_read_bytes_per_gpu_total": "gpu_read_bytes_total",
    "vllm:estimated_write_bytes_per_gpu_total": "gpu_write_bytes_total",
}

# Regex patterns for parsing Prometheus text format
GAUGE_PATTERN = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)\s+([0-9eE.+-]+)$')
COUNTER_PATTERN = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)\s+([0-9eE.+-]+)$')
LABELED_PATTERN = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)\{([^}]*)\}\s+([0-9eE.+-]+)$')


class MetricsCollector:
    def __init__(self, endpoint: str, output_dir: str, run_id: str, interval: float = 1.0, duration: float = None):
        self.endpoint = endpoint
        self.output_dir = output_dir
        self.run_id = run_id
        self.interval = interval
        self.duration = duration
        self.output_file = os.path.join(output_dir, f"{run_id}_vllm_metrics.jsonl")
        self.running = True
        self.start_time = None
        self.sample_count = 0

        # Register signal handler
        signal.signal(signal.SIGTERM, self._handle_sigterm)
        signal.signal(signal.SIGINT, self._handle_sigterm)

    def _handle_sigterm(self, signum, frame):
        print(f"\n[{datetime.now().isoformat()}] Received signal {signum}, flushing and exiting...")
        self.running = False

    def parse_prometheus_metrics(self, text: str) -> dict[str, Any]:
        """Parse Prometheus text format and extract metrics."""
        metrics = {}
        lines = text.strip().split('\n')

        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            # Try labeled format first
            match = LABELED_PATTERN.match(line)
            if match:
                metric_name = match.group(1)
                labels = match.group(2)
                value = float(match.group(3))

                # For request_success_total, extract the finished_reason label
                if metric_name == "vllm:request_success_total":
                    reason_match = re.search(r'finished_reason="([^"]+)"', labels)
                    if reason_match:
                        key = f"request_success_{reason_match.group(1)}"
                        metrics[key] = value
                    continue

                # Skip histogram buckets (le label), only collect _sum and _count
                if 'le=' in labels:
                    continue

                # Check if this metric is in our collection list
                if metric_name in METRICS_TO_COLLECT:
                    output_key = METRICS_TO_COLLECT[metric_name]
                    metrics[output_key] = value
                continue

            # Try simple format (no labels)
            match = GAUGE_PATTERN.match(line)
            if match:
                metric_name = match.group(1)
                value = float(match.group(2))

                if metric_name in METRICS_TO_COLLECT:
                    output_key = METRICS_TO_COLLECT[metric_name]
                    metrics[output_key] = value

        return metrics

    def fetch_metrics(self) -> dict[str, Any]:
        """Fetch metrics from vLLM endpoint."""
        try:
            response = requests.get(self.endpoint, timeout=5)
            response.raise_for_status()
            return self.parse_prometheus_metrics(response.text)
        except requests.RequestException as e:
            return {"error": str(e)}

    def collect_sample(self) -> dict[str, Any]:
        """Collect a single sample with timestamp."""
        now = datetime.now(timezone.utc)
        epoch = time.time()

        metrics = self.fetch_metrics()

        return {
            "timestamp": now.isoformat(),
            "epoch": epoch,
            "elapsed_seconds": epoch - self.start_time if self.start_time else 0,
            "sample_num": self.sample_count,
            "metrics": metrics
        }

    def run(self):
        """Main collection loop."""
        os.makedirs(self.output_dir, exist_ok=True)

        self.start_time = time.time()
        print(f"[{datetime.now().isoformat()}] Starting metrics collection")
        print(f"  Endpoint: {self.endpoint}")
        print(f"  Output: {self.output_file}")
        print(f"  Interval: {self.interval}s")
        if self.duration:
            print(f"  Duration: {self.duration}s")
        print()

        with open(self.output_file, 'w') as f:
            while self.running:
                sample = self.collect_sample()
                f.write(json.dumps(sample) + '\n')
                f.flush()
                self.sample_count += 1

                if self.sample_count % 10 == 0:
                    print(f"[{datetime.now().isoformat()}] Collected {self.sample_count} samples, "
                          f"kv_cache_usage={sample['metrics'].get('kv_cache_usage_perc', 'N/A'):.4f}" if isinstance(sample['metrics'].get('kv_cache_usage_perc'), (int, float)) else f"[{datetime.now().isoformat()}] Collected {self.sample_count} samples")

                # Check duration limit
                if self.duration and (time.time() - self.start_time) >= self.duration:
                    print(f"\n[{datetime.now().isoformat()}] Duration limit reached ({self.duration}s)")
                    self.running = False
                    break

                # Sleep for interval (but check running flag frequently for responsive shutdown)
                sleep_end = time.time() + self.interval
                while time.time() < sleep_end and self.running:
                    time.sleep(0.1)

        elapsed = time.time() - self.start_time
        print(f"\n[{datetime.now().isoformat()}] Collection complete")
        print(f"  Total samples: {self.sample_count}")
        print(f"  Total duration: {elapsed:.1f}s")
        print(f"  Output file: {self.output_file}")

        # Write summary
        summary = {
            "run_id": self.run_id,
            "start_time": datetime.fromtimestamp(self.start_time, tz=timezone.utc).isoformat(),
            "end_time": datetime.now(timezone.utc).isoformat(),
            "total_samples": self.sample_count,
            "total_duration_seconds": elapsed,
            "output_file": self.output_file
        }
        summary_file = os.path.join(self.output_dir, f"{self.run_id}_metrics_summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"  Summary: {summary_file}")


def main():
    parser = argparse.ArgumentParser(description="Collect vLLM metrics to JSONL")
    parser.add_argument("--output-dir", required=True, help="Output directory for metrics file")
    parser.add_argument("--run-id", required=True, help="Unique run identifier")
    parser.add_argument("--endpoint", default="http://localhost:8000/metrics", help="vLLM metrics endpoint")
    parser.add_argument("--interval", type=float, default=1.0, help="Collection interval in seconds")
    parser.add_argument("--duration", type=float, default=None, help="Maximum collection duration in seconds")

    args = parser.parse_args()

    collector = MetricsCollector(
        endpoint=args.endpoint,
        output_dir=args.output_dir,
        run_id=args.run_id,
        interval=args.interval,
        duration=args.duration
    )
    collector.run()


if __name__ == "__main__":
    main()