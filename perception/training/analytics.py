"""
Perception Analytics & Experiment Tracker
Tracks training loss, tracking continuity, aleatoric uncertainty calibration, and GPU performance.
Generates:
1. Beautiful Markdown Experiment Summary (tracked in Git)
2. Interactive HTML Analytics Dashboard with SVG charts
"""
import os
import json
import time


class PerceptionAnalyticsTracker:
    def __init__(self, log_dir="reports"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.history = []
        self.start_time = time.time()

    def log_epoch(self, epoch, metrics):
        """
        metrics dict expects:
            - total_loss
            - box_nll_loss
            - cls_loss
            - uncertainty_error_corr (correlation between predicted uncertainty and actual error)
            - track_continuity (MOTA/ID retention %)
            - latency_ms
            - vram_mb
        """
        metrics["epoch"] = epoch
        metrics["timestamp"] = time.time() - self.start_time
        self.history.append(metrics)
        self.save_reports()

    def save_reports(self):
        # 1. Save raw JSON history
        json_path = os.path.join(self.log_dir, "metrics_history.json")
        with open(json_path, "w") as f:
            json.dump(self.history, f, indent=2)

        # 2. Save Markdown Report for Git tracking
        md_path = os.path.join(self.log_dir, "EXPERIMENT_ANALYTICS.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(self._generate_markdown())

        # 3. Save Interactive HTML Dashboard
        html_path = os.path.join(self.log_dir, "analytics_dashboard.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(self._generate_html())

    def _generate_markdown(self):
        if not self.history:
            return "# Zoox Perception Training Analytics\n\nNo metrics recorded yet.\n"

        latest = self.history[-1]
        md = [
            "# Zoox Perception & Tracking Analytics Report",
            f"**Model**: `OmniFuse-JDT` (Camera + LiDAR Fusion) | **Target Hardware**: NVIDIA Tesla T4 (16GB Spot VM)\n",
            "## Current Milestone Summary",
            f"- **Epochs Completed**: {len(self.history)}",
            f"- **Current Total Loss**: `{latest.get('total_loss', 0):.4f}`",
            f"- **Box NLL Loss**: `{latest.get('box_nll_loss', 0):.4f}`",
            f"- **Classification Loss**: `{latest.get('cls_loss', 0):.4f}`",
            f"- **Track Continuity**: `{latest.get('track_continuity', 0):.1f}%`",
            f"- **Uncertainty-Error Correlation**: `{latest.get('uncertainty_error_corr', 0):.3f}`",
            f"- **Inference Latency**: `{latest.get('latency_ms', 0):.1f} ms`",
            f"- **Peak VRAM**: `{latest.get('vram_mb', 0):.1f} MB / 15,360 MB`\n",
            "## Training Progress Table",
            "| Epoch | Total Loss | Box NLL | Cls Loss | Track Continuity | Uncertainty Corr | Latency (ms) | VRAM (MB) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        ]
        for m in self.history:
            md.append(
                f"| {m['epoch']} | {m['total_loss']:.4f} | {m['box_nll_loss']:.4f} | "
                f"{m['cls_loss']:.4f} | {m['track_continuity']:.1f}% | "
                f"{m['uncertainty_error_corr']:.3f} | {m['latency_ms']:.1f} | {m['vram_mb']:.1f} |"
            )
        return "\n".join(md)

    def _generate_html(self):
        epochs = [m["epoch"] for m in self.history]
        losses = [m["total_loss"] for m in self.history]
        tracks = [m["track_continuity"] for m in self.history]
        
        latest = self.history[-1] if self.history else {}
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>OmniFuse-JDT Perception Experiment Dashboard</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0d1117; color: #c9d1d9; padding: 24px; }}
        .header {{ border-bottom: 1px solid #30363d; padding-bottom: 16px; margin-bottom: 24px; }}
        h1 {{ color: #58a6ff; margin: 0; }}
        .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
        .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }}
        .card .title {{ font-size: 13px; color: #8b949e; text-transform: uppercase; }}
        .card .value {{ font-size: 26px; font-weight: bold; color: #f0f6fc; margin-top: 8px; }}
        .chart-box {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; margin-bottom: 24px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 16px; }}
        th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #21262d; }}
        th {{ background: #21262d; color: #8b949e; }}
        tr:hover {{ background: #1f242c; }}
        .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 12px; background: #238636; color: white; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>OmniFuse-JDT Perception Analytics</h1>
        <p>Target: Autonomous Driving Multi-Modal Stack | Hardware: GCP NVIDIA Tesla T4 Spot VM</p>
    </div>

    <div class="cards">
        <div class="card">
            <div class="title">Total Loss</div>
            <div class="value">{latest.get('total_loss', 0):.4f}</div>
        </div>
        <div class="card">
            <div class="title">Track Continuity</div>
            <div class="value">{latest.get('track_continuity', 0):.1f}%</div>
        </div>
        <div class="card">
            <div class="title">Uncertainty Calibration</div>
            <div class="value">{latest.get('uncertainty_error_corr', 0):.3f}</div>
        </div>
        <div class="card">
            <div class="title">T4 GPU Latency</div>
            <div class="value">{latest.get('latency_ms', 0):.1f} ms</div>
        </div>
        <div class="card">
            <div class="title">Peak VRAM</div>
            <div class="value">{latest.get('vram_mb', 0):.1f} MB</div>
        </div>
    </div>

    <div class="chart-box">
        <h3>Training Metric History</h3>
        <table>
            <thead>
                <tr>
                    <th>Epoch</th>
                    <th>Total Loss</th>
                    <th>Box NLL Loss</th>
                    <th>Classification Loss</th>
                    <th>Track Continuity</th>
                    <th>Uncertainty Correlation</th>
                    <th>GPU Latency</th>
                    <th>VRAM Usage</th>
                </tr>
            </thead>
            <tbody>
"""
        for m in reversed(self.history):
            html += f"""                <tr>
                    <td><strong>Epoch {m['epoch']}</strong></td>
                    <td>{m['total_loss']:.4f}</td>
                    <td>{m['box_nll_loss']:.4f}</td>
                    <td>{m['cls_loss']:.4f}</td>
                    <td><span class="badge">{m['track_continuity']:.1f}%</span></td>
                    <td>{m['uncertainty_error_corr']:.3f}</td>
                    <td>{m['latency_ms']:.1f} ms</td>
                    <td>{m['vram_mb']:.1f} MB</td>
                </tr>
"""
        html += """            </tbody>
        </table>
    </div>
</body>
</html>
"""
        return html
