#!/usr/bin/env python3
"""
SWE-bench Pro runner — clone repo, checkout base commit, solve with vLLM.

No Docker needed. Clones repos locally, checks out base commit,
sends problem statement to vLLM (gpt-oss-120b), collects the diff.

Usage:
    python3 run_swebench_local.py [--num 20] [--start 0] [--output-dir DIR]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

# ── Config ──────────────────────────────────────────────────────────────
VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("VLLM_MODEL", "/home/nvidia/my_project/gpt-oss-120b/openai-mirror/gpt-oss-120b")
API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_ENDPOINT"] = HF_ENDPOINT

WORK_DIR = Path("/tmp/swebench_run")
MAX_STEPS = 20
STEP_TIMEOUT = 300  # seconds per step


def log(msg, **kwargs):
    """Print with auto-flush."""
    print(msg, flush=True, **kwargs)

def run_cmd(cmd, cwd=None, timeout=None):
    """Run a shell command, return (stdout, stderr, returncode)."""
    timeout = timeout or STEP_TIMEOUT
    try:
        r = subprocess.run(
            cmd, shell=True, cwd=cwd,
            capture_output=True, text=True, timeout=timeout
        )
        return r.stdout[:8000], r.stderr[:2000], r.returncode
    except subprocess.TimeoutExpired:
        return "", "Command timed out", -1


def llm_call(messages, max_tokens=4096):
    """Call vLLM OpenAI-compatible API (non-streaming for reasoning models)."""
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    try:
        resp = requests.post(f"{VLLM_URL}/chat/completions", headers=headers, json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        # gpt-oss uses reasoning models: try content first, then reasoning
        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = message.get("content", "") or message.get("reasoning", "")
        return content
    except Exception as e:
        return f"ERROR: {e}"


def get_available_tasks(n_tasks=20, start=0):
    """Load Python tasks from SWE-bench Pro."""
    from datasets import load_dataset
    ds = load_dataset("ScaleAI/SWE-bench_Pro", split="test", token=True)
    python_tasks = [t for t in ds if t.get("repo_language") == "python"]
    return python_tasks[start:start + n_tasks]


def clone_and_setup(task):
    """Download repo archive at specific commit. Returns work dir or None."""
    instance_id = task["instance_id"]
    repo = task["repo"]
    base_commit = task["base_commit"]
    task_dir = WORK_DIR / instance_id

    if task_dir.exists():
        # Check if it has a .git directory (already set up properly)
        if (task_dir / ".git").exists():
            return str(task_dir)
        # Has files but no git - re-setup
        import shutil
        shutil.rmtree(str(task_dir))

    task_dir.mkdir(parents=True, exist_ok=True)

    # Use GitHub archive download (much faster than git clone)
    archive_url = f"https://github.com/{repo}/archive/{base_commit}.tar.gz"
    log(f"  Downloading {repo}@{base_commit[:8]}...")
    stdout, stderr, rc = run_cmd(
        f"curl -sL {archive_url} | tar xz --strip-components=1 -C .",
        cwd=str(task_dir), timeout=180
    )
    if rc != 0:
        # Try .zip fallback
        archive_url = f"https://github.com/{repo}/archive/{base_commit}.zip"
        log(f"  tar failed, trying zip...")
        stdout, stderr, rc = run_cmd(
            f"curl -sL {archive_url} -o /tmp/sb_archive.zip && "
            f"unzip -q /tmp/sb_archive.zip -d /tmp/sb_extract && "
            f"cp -r /tmp/sb_extract/*/{task_dir.name}/* {task_dir}/ 2>/dev/null || "
            f"cp -r /tmp/sb_extract/*/* {task_dir}/ 2>/dev/null || "
            f"(cd /tmp/sb_extract && find . -maxdepth 1 -type d | head -5)",
            cwd=str(task_dir), timeout=180
        )
        if rc != 0:
            log(f"  Download failed: {stderr[:200]}")
            return None

    # Initialize git repo for diff tracking
    run_cmd("git init && git add -A && git commit -m 'base'", cwd=str(task_dir), timeout=30)

    return str(task_dir)


def solve_task(task, work_dir):
    """Run the agent loop: problem statement -> bash -> observe -> repeat."""
    problem = task["problem_statement"]
    repo = task["repo"]
    instance_id = task["instance_id"]

    # Build system prompt
    system_prompt = f"""You are a software engineer working on {repo}.
Your working directory is {work_dir} containing the cloned repository.

TASK: Fix the issue described below by editing source code files.

<issue>
{problem}
</issue>

RULES:
- Execute bash commands to explore and fix the issue
- DO NOT modify test files or config files (pyproject.toml, setup.cfg, etc.)
- Make minimal, targeted changes

HOW TO EDIT FILES (use these commands, NOT apply_patch):

1. For small replacements in a file:
```bash
sed -i 's/old_text/new_text/' path/to/file.py
```

2. For inserting a line after a match:
```bash
sed -i '/matching_line/a\\new_line_here' path/to/file.py
```

3. For inserting before a match:
```bash
sed -i '/matching_line/i\\new_line_above' path/to/file.py
```

4. For creating a new file or overwriting:
```bash
cat > path/to/file.py << 'ENDOFFILE'
file contents here
ENDOFFILE
```

5. For appending to a file:
```bash
cat >> path/to/file.py << 'ENDOFFILE'
appended contents
ENDOFFILE
```

6. For complex edits, use Python:
```bash
python3 -c "
p = 'path/to/file.py'
text = open(p).read()
text = text.replace('OLD', 'NEW')
open(p, 'w').write(text)
"
```

Respond with your reasoning and ONE bash command:
ACTION: <what you're doing>
```bash
<command>
```

When done, submit with:
ACTION: Submit final patch
```bash
echo COMPLETE
```
"""

    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": f"Here is the issue to fix:\n\n{problem}\n\nStart by exploring the codebase. Your working directory is {work_dir}."})

    steps = []
    for step in range(MAX_STEPS):
        log(f"    Step {step + 1}/{MAX_STEPS}...")
        step_start = time.time()

        # Call LLM
        response = llm_call(messages, max_tokens=4096)
        step_duration = time.time() - step_start

        # Extract bash command
        import re
        bash_match = re.search(r'```(?:bash|sh|shell)?\s*\n(.*?)```', response, re.DOTALL)
        if not bash_match:
            # Try single backtick
            bash_match = re.search(r'`(.+?)`', response, re.DOTALL)

        action_desc = ""
        action_match = re.search(r'ACTION:\s*(.+?)(?:\n|$)', response)
        if action_match:
            action_desc = action_match.group(1).strip()

        if bash_match:
            command = bash_match.group(1).strip()
        else:
            command = None

        if command == "echo COMPLETE" or "echo COMPLETE" in response:
            steps.append({
                "step": step,
                "action": action_desc or "submit",
                "response_preview": response[:500],
                "duration": step_duration,
                "is_submit": True,
            })
            break

        if command:
            # Execute command
            stdout, stderr, rc = run_cmd(command, cwd=work_dir)
            output = stdout
            if stderr:
                output += "\n[stderr]\n" + stderr
            output = output[:4000]  # Truncate

            steps.append({
                "step": step,
                "action": action_desc or command[:100],
                "command": command,
                "returncode": rc,
                "output_preview": output[:500],
                "duration": step_duration,
            })

            # Truncate output for context
            if len(output) > 2000:
                output = output[:1000] + "\n... [truncated] ...\n" + output[-1000:]

            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": f"Command: {command}\nReturn code: {rc}\nOutput:\n{output}"})
        else:
            steps.append({
                "step": step,
                "action": action_desc or "no command",
                "response_preview": response[:500],
                "duration": step_duration,
            })
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": "Please provide a bash command to execute."})

    return steps


def collect_patch(work_dir):
    """Collect git diff as the solution patch."""
    stdout, stderr, rc = run_cmd("git diff", cwd=work_dir, timeout=30)
    return stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=20, help="Number of tasks to run")
    parser.add_argument("--start", type=int, default=0, help="Start index")
    parser.add_argument("--output-dir", default="swebench_results", help="Output directory")
    args = parser.parse_args()

    results_dir = Path(args.output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    log(f"========================================")
    log(f"SWE-bench Pro + gpt-oss-120b (local)")
    log(f"Tasks: {args.start} to {args.start + args.num - 1}")
    log(f"Output: {results_dir}")
    log(f"========================================")

    # Load tasks
    log("Loading tasks from SWE-bench Pro...")
    tasks = get_available_tasks(n_tasks=args.num, start=args.start)
    log(f"Loaded {len(tasks)} Python tasks")

    results = []
    for idx, task in enumerate(tasks):
        instance_id = task["instance_id"]
        repo = task["repo"]

        # Check if already done
        result_file = results_dir / f"{instance_id}.json"
        if result_file.exists():
            log(f"\n[{idx+1}/{len(tasks)}] {instance_id} — already done, skipping")
            continue

        log(f"\n{'='*60}")
        log(f"[{idx+1}/{len(tasks)}] {instance_id}")
        log(f"Repo: {repo}")
        log(f"Issue: {task['problem_statement'][:120]}...")

        task_start = time.time()

        # Clone and setup
        work_dir = clone_and_setup(task)
        if not work_dir:
            log(f"  FAILED to set up repo")
            result = {
                "instance_id": instance_id,
                "repo": repo,
                "status": "setup_failed",
                "error": f"Could not clone/checkout {repo}",
            }
            with open(result_file, "w") as f:
                json.dump(result, f, indent=2)
            results.append(result)
            continue

        # Solve
        log(f"  Running agent (max {MAX_STEPS} steps)...")
        try:
            steps = solve_task(task, work_dir)
        except Exception as e:
            log(f"  ERROR during solving: {e}")
            steps = []

        # Collect patch
        patch = collect_patch(work_dir)
        has_changes = len(patch.strip()) > 0

        task_duration = time.time() - task_start

        result = {
            "instance_id": instance_id,
            "repo": repo,
            "base_commit": task["base_commit"],
            "status": "completed",
            "has_changes": has_changes,
            "patch_size": len(patch),
            "num_steps": len(steps),
            "task_duration_seconds": round(task_duration, 1),
            "steps": steps,
            "patch_preview": patch[:2000] if has_changes else "",
        }

        with open(result_file, "w") as f:
            json.dump(result, f, indent=2)
        results.append(result)

        log(f"  Done: {len(steps)} steps, {'has changes' if has_changes else 'no changes'}, {task_duration:.0f}s")

    # Summary
    total_time = time.time() - start_time
    completed = [r for r in results if r.get("status") == "completed"]
    has_changes = [r for r in completed if r.get("has_changes")]

    log(f"\n{'='*60}")
    log(f"SUMMARY")
    log(f"{'='*60}")
    log(f"Total tasks: {len(results)}")
    log(f"Completed: {len(completed)}")
    log(f"Setup failed: {len(results) - len(completed)}")
    log(f"Tasks with changes: {len(has_changes)}")
    log(f"Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    log(f"Avg time/task: {total_time/max(len(results),1):.0f}s")

    # Save summary
    summary = {
        "model": MODEL.split("/")[-1],
        "total_tasks": len(results),
        "completed": len(completed),
        "setup_failed": len(results) - len(completed),
        "has_changes": len(has_changes),
        "total_time_seconds": round(total_time, 1),
        "avg_time_per_task": round(total_time / max(len(results), 1), 1),
        "results": [
            {
                "instance_id": r["instance_id"],
                "repo": r.get("repo", ""),
                "status": r.get("status", ""),
                "has_changes": r.get("has_changes", False),
                "num_steps": r.get("num_steps", 0),
                "task_duration": r.get("task_duration_seconds", 0),
            }
            for r in results
        ],
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log(f"\nResults saved to: {results_dir}")
    log(f"Summary: {results_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
