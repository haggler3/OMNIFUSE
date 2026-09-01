"""
Master Perception Training & Analytics Pipeline.
Executes training on GPU, generates diagnostic plots, and produces Git-ready analytics reports.
"""
import os
import torch
from perception.datasets.kitti_tracking import KITTITrackingDataset
from perception.training.trainer import OmniFuseTrainer
from perception.visualization.visualizer import PerceptionVisualizer

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"🚀 Launching OmniFuse-JDT Training on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 60)

    # 1. Prepare Dataset
    print("\n📦 Initializing KITTI Tracking Dataset...")
    dataset = KITTITrackingDataset(num_frames=20)
    print(f"Loaded {len(dataset)} sequential multi-modal tracking frames.")

    # 2. Setup Trainer
    trainer = OmniFuseTrainer(device=device, lr=2e-3)
    visualizer = PerceptionVisualizer()

    # 3. Train for 3 Epochs
    num_epochs = 3
    for epoch in range(1, num_epochs + 1):
        print(f"\n--- Epoch {epoch}/{num_epochs} ---")
        metrics = trainer.train_epoch(dataset, epoch)
        print(
            f"Epoch {epoch} Results | "
            f"Loss: {metrics['total_loss']:.4f} (NLL Box: {metrics['box_nll_loss']:.4f}) | "
            f"Track Continuity: {metrics['track_continuity']:.1f}% | "
            f"Uncertainty Corr: {metrics['uncertainty_error_corr']:.3f} | "
            f"Latency: {metrics['latency_ms']:.1f}ms | VRAM: {metrics['vram_mb']:.1f}MB"
        )

    # 4. Generate Visual Inspection Diagnostic
    print("\n🎨 Generating Perception Diagnostics & Uncertainty Visualization...")
    trainer.model.eval()
    sample_frame = dataset[0]
    with torch.no_grad():
        img_in = sample_frame["image"].unsqueeze(0).to(device)
        lidar_in = sample_frame["lidar_points"].unsqueeze(0).to(device)
        preds = trainer.model(img_in, lidar_in)
        vis_path = visualizer.plot_frame_diagnostics(
            0, sample_frame["image"], preds, save_name="tracking_uncertainty_demo.png"
        )
    print(f"✅ Visualization saved to: {vis_path}")

    # 5. Output summary
    print("\n" + "=" * 60)
    print("✨ Training & Analytics Pipeline Completed Successfully!")
    print(f"📊 Markdown Report:  reports/EXPERIMENT_ANALYTICS.md")
    print(f"🌐 HTML Dashboard:   reports/analytics_dashboard.html")
    print(f"🖼️ Diagnostic Plot:  {vis_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
