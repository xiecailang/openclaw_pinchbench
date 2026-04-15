#!/usr/bin/env python3
"""Generate SWE-bench results summary HTML dashboard.

Reads SWE-bench config, task list, and any log files to create a summary page.
"""

import json
import sys
from pathlib import Path

def generate_html(results_dir: str, config_path: str) -> str:
    results_dir = Path(results_dir)
    config_path = Path(config_path)

    # Load task list
    tasks = []
    task_list_file = results_dir / "task_list.json"
    if task_list_file.exists():
        with open(task_list_file) as f:
            for line in f:
                if line.strip():
                    tasks.append(json.loads(line))

    first_20 = tasks[:20]

    # Parse logs
    log_files = sorted(results_dir.glob("instance_*.log"))
    log_map = {}
    for log in log_files:
        instance_id = log.stem
        content = log.read_text()
        status = "unknown"
        error = ""
        started = ""
        completed = ""

        if "Error response from daemon" in content:
            if "request canceled" in content or "Timeout" in content:
                status = "failed"
                error = "Docker Hub 连接超时 (网络限制)"
            elif "connection reset" in content:
                status = "failed"
                error = "Docker Hub 连接被重置 (网络限制)"
            else:
                status = "failed"
                error = "Docker 拉取失败"
        elif "exit status 126" in content:
            status = "failed"
            error = "Docker 容器启动失败 (权限错误)"
        elif "exit status 125" in content:
            status = "failed"
            error = "Docker 启动失败 (exit 125)"
        elif "COMPLETE_TASK_AND_SUBMIT" in content:
            status = "completed"
        elif "Unknown split" in content:
            status = "failed"
            error = "数据集 split 错误 (--split 应为 test 而非 dev)"
        elif "mini-swe-agent version" in content:
            status = "started"
            error = "任务启动中，尚未完成"

        for line in content.split("\n"):
            if "Started:" in line:
                started = line.split("Started:")[1].strip()
            if "Completed:" in line:
                completed = line.split("Completed:")[1].strip()

        log_map[instance_id] = {
            "status": status,
            "error": error,
            "started": started,
            "completed": completed,
            "log_size_kb": round(log.stat().st_size / 1024, 1),
        }

    # Build task statuses
    task_statuses = []
    for t in first_20:
        tid = t["instance_id"]
        tid_core = tid.rsplit("-v", 1)[0] if "-v" in tid else tid
        found = None
        for log_id, info in log_map.items():
            log_core = log_id.rsplit("-v", 1)[0] if "-v" in log_id else log_id
            if tid_core == log_core:
                found = info
                break
        repo = t.get("repo", "")
        task_statuses.append({
            "instance_id": tid,
            "repo": repo,
            "status": found["status"] if found else "not_run",
            "error": found["error"] if found else "未执行",
            "started": found["started"] if found else "",
            "completed": found["completed"] if found else "",
            "log_size_kb": found["log_size_kb"] if found else 0,
        })

    # Counts
    completed = sum(1 for t in task_statuses if t["status"] == "completed")
    failed = sum(1 for t in task_statuses if t["status"] == "failed")
    started = sum(1 for t in task_statuses if t["status"] == "started")
    not_run = sum(1 for t in task_statuses if t["status"] == "not_run")

    # Status colors
    status_colors = {
        "completed": "#4caf50",
        "started": "#ff9800",
        "failed": "#f44336",
        "not_run": "#9e9e9e",
        "running": "#ff9800",
        "unknown": "#757575",
    }
    status_labels = {
        "completed": "完成",
        "started": "运行中",
        "failed": "失败",
        "not_run": "未执行",
        "running": "运行中",
        "unknown": "未知",
    }

    # Build rows
    rows_html = ""
    for i, t in enumerate(task_statuses, 1):
        color = status_colors.get(t["status"], "#757575")
        label = status_labels.get(t["status"], t["status"])
        short_id = t["instance_id"][:60] + "..." if len(t["instance_id"]) > 60 else t["instance_id"]
        rows_html += f"""    <tr>
      <td>{i}</td>
      <td title="{t['instance_id']}">{short_id}</td>
      <td>{t['repo']}</td>
      <td><span class="badge" style="background:{color}">{label}</span></td>
      <td>{t['error']}</td>
      <td>{t['started']}</td>
      <td>{t['log_size_kb']}KB</td>
    </tr>
"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SWE-bench Pro Results Summary</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1a2e; color: #e0e0e0; padding: 20px; }}
.container {{ max-width: 1400px; margin: 0 auto; }}
h1 {{ text-align: center; margin-bottom: 8px; font-size: 24px; color: #fff; }}
.subtitle {{ text-align: center; color: #888; margin-bottom: 24px; font-size: 14px; }}
.summary-bar {{ display: flex; gap: 16px; justify-content: center; flex-wrap: wrap; margin-bottom: 24px; }}
.summary-card {{ background: #16213e; border-radius: 12px; padding: 16px 24px; text-align: center; min-width: 140px; }}
.summary-card .value {{ font-size: 32px; font-weight: bold; }}
.summary-card .label {{ font-size: 12px; color: #888; margin-top: 4px; }}
.card-green .value {{ color: #4caf50; }}
.card-red .value {{ color: #f44336; }}
.card-orange .value {{ color: #ff9800; }}
.card-gray .value {{ color: #9e9e9e; }}
.card-blue .value {{ color: #2196f3; }}
table {{ width: 100%; border-collapse: collapse; background: #16213e; border-radius: 12px; overflow: hidden; }}
th {{ background: #0f3460; padding: 12px 16px; text-align: left; font-size: 13px; color: #aaa; text-transform: uppercase; letter-spacing: 1px; }}
td {{ padding: 10px 16px; font-size: 13px; border-top: 1px solid #1a1a3e; }}
tr:hover {{ background: #1a1a3e; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 11px; color: #fff; font-weight: bold; }}
.info-box {{ background: #16213e; border-radius: 12px; padding: 20px; margin-bottom: 24px; border-left: 4px solid #f44336; }}
.info-box h3 {{ margin-bottom: 8px; color: #f44336; }}
.info-box p {{ color: #aaa; line-height: 1.6; font-size: 14px; }}
.info-box code {{ background: #0f3460; padding: 2px 6px; border-radius: 4px; font-size: 13px; }}
</style>
</head>
<body>
<div class="container">
<h1>SWE-bench Pro Results Summary</h1>
<p class="subtitle">Model: gpt-oss-120b | Subset: ScaleAI/SWE-bench_Pro | Split: test</p>

<div class="summary-bar">
  <div class="summary-card card-blue">
    <div class="value">20</div>
    <div class="label">计划任务</div>
  </div>
  <div class="summary-card card-green">
    <div class="value">{completed}</div>
    <div class="label">成功</div>
  </div>
  <div class="summary-card card-red">
    <div class="value">{failed}</div>
    <div class="label">失败</div>
  </div>
  <div class="summary-card card-orange">
    <div class="value">{started}</div>
    <div class="label">运行中</div>
  </div>
  <div class="summary-card card-gray">
    <div class="value">{not_run}</div>
    <div class="label">未执行</div>
  </div>
</div>

<div class="info-box">
  <h3>运行失败原因</h3>
  <p>SWE-bench 需要为每个任务拉取对应的 Docker 镜像 (<code>swebench/sweb.eval.x86_64.*</code>)。
  这些镜像体积较大（数 GB），当前环境的 Docker 镜像源无法从 Docker Hub 拉取到这些特定镜像。
  小镜像（如 hello-world）可以正常拉取，说明 Docker 镜像源基本可用，但 SWE-bench 专用镜像未被中国镜像站缓存。</p>
  <p style="margin-top: 8px;">解决方案：需要在能够直连 Docker Hub 的环境中运行，或提前准备好所需的 Docker 镜像。</p>
</div>

<table>
  <thead>
    <tr>
      <th>#</th>
      <th>Instance ID</th>
      <th>Repo</th>
      <th>状态</th>
      <th>错误信息</th>
      <th>开始时间</th>
      <th>日志大小</th>
    </tr>
  </thead>
  <tbody>
{rows_html}  </tbody>
</table>
</div>
</body>
</html>
"""
    return html

if __name__ == "__main__":
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "swebench_results"
    config = sys.argv[2] if len(sys.argv) > 2 else "swebench_config.yaml"
    html = generate_html(results_dir, config)
    output = Path("swebench_dashboard.html")
    output.write_text(html, encoding="utf-8")
    print(f"Dashboard saved to: {output}")
