"""
Generates high-fidelity perception diagnostics with 3D wireframe boxes, BEV ellipses, and latent PCA clusters.
"""
import torch
from perception.models.omnifuse import ZooxPerceptionJDT
from perception.datasets.kitti_tracking import KITTITrackingDataset
from perception.visualization.visualizer import PerceptionVisualizer

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating high-fidelity visualizer diagnostics on {device}...")
    dataset = KITTITrackingDataset(num_frames=5)
    model = ZooxPerceptionJDT().to(device).eval()
    visualizer = PerceptionVisualizer()

    sample = dataset[0]
    with torch.no_grad():
        img = sample["image"].unsqueeze(0).to(device)
        pts = sample["lidar_points"].unsqueeze(0).to(device)
        preds = model(img, pts)
        save_path = visualizer.plot_frame_diagnostics(
            0, sample["image"], preds, save_name="tracking_uncertainty_demo.png"
        )
    print(f"Successfully generated: {save_path}")

if __name__ == "__main__":
    main()
