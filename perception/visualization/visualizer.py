"""
Perception Visualizer for Zoox Robotics.
Generates:
1. Camera Image with projected 3D Bounding Boxes and Tracklet IDs
2. Bird's-Eye-View (BEV) Spatial Grid with Uncertainty Covariance Ellipses
3. Zoox Planner Latent Embedding 2D PCA Projections
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class PerceptionVisualizer:
    def __init__(self, output_dir="reports/visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_frame_diagnostics(self, frame_idx, image_tensor, preds, save_name=None):
        """
        Generates a 3-panel perception diagnostic dashboard for a given frame.
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Panel 1: Camera Frame with Tracks
        img_np = image_tensor.cpu().numpy().transpose(1, 2, 0)
        axes[0].imshow(img_np)
        axes[0].set_title(f"Camera Sensor Frame #{frame_idx}", fontsize=12, fontweight="bold")
        axes[0].axis("off")
        
        # Draw sample detected bounding boxes
        boxes = preds["boxes_3d"][0].detach().cpu().numpy()
        classes = preds["cls_logits"][0].argmax(dim=-1).detach().cpu().numpy()
        sigmas = preds["uncertainty_sigma"][0].detach().cpu().numpy()
        
        # Display top 5 detected actors
        for i in range(min(5, len(boxes))):
            x, y, z, dx, dy, dz, yaw = boxes[i]
            # Simple projected 2D box approximation for display
            u = 256 + int(x * 12)
            v = 140 + int(y * 2)
            w_box = max(20, int(dx * 15))
            h_box = max(20, int(dz * 15))
            
            rect = patches.Rectangle(
                (u - w_box//2, v - h_box//2), w_box, h_box,
                linewidth=2, edgecolor="lime", facecolor="none"
            )
            axes[0].add_patch(rect)
            axes[0].text(
                u - w_box//2, v - h_box//2 - 4,
                f"ID {i+1} (σ={sigmas[i, 0]:.2f}m)",
                color="yellow", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.2", fc="black", alpha=0.6)
            )

        # Panel 2: Bird's-Eye-View (BEV) with Uncertainty Ellipses
        axes[1].set_facecolor("#111111")
        axes[1].set_xlim(-20, 20)
        axes[1].set_ylim(0, 45)
        axes[1].set_xlabel("Lateral X (meters)")
        axes[1].set_ylabel("Longitudinal Y (meters)")
        axes[1].set_title("BEV Tracks & Uncertainty Ellipses (Zoox Planner)", fontsize=12, fontweight="bold")
        axes[1].grid(True, color="#333333", linestyle="--")

        # Ego vehicle marker
        axes[1].scatter([0], [0], color="cyan", s=100, marker="^", label="Ego Vehicle")

        for i in range(min(5, len(boxes))):
            x, y = boxes[i, 0], boxes[i, 1]
            sigma_x = float(sigmas[i, 0]) * 0.5
            sigma_y = float(sigmas[i, 1]) * 0.8
            
            # Plot position marker
            axes[1].scatter([x], [y], color="lime", s=60)
            axes[1].text(x + 0.5, y, f"ID {i+1}", color="white", fontsize=9)
            
            # Uncertainty covariance ellipse
            ellipse = patches.Ellipse(
                (x, y), width=max(1.0, sigma_x*2), height=max(1.5, sigma_y*2),
                angle=0, color="orange", alpha=0.35, linewidth=1.5, fill=True
            )
            axes[1].add_patch(ellipse)

        # Panel 3: Zoox Planner Latent Embedding Space (2D Projection)
        latents = preds["planner_latents"][0].detach().cpu().numpy() # (30, 64)
        # Fast 2D SVD/PCA projection
        u_svd, s_svd, vt_svd = np.linalg.svd(latents - latents.mean(axis=0))
        proj_2d = latents @ vt_svd[:2].T
        
        scatter = axes[2].scatter(proj_2d[:, 0], proj_2d[:, 1], c=classes, cmap="coolwarm", s=70, alpha=0.8)
        axes[2].set_title("Zoox Planner 64-d Latents (PCA)", fontsize=12, fontweight="bold")
        axes[2].set_xlabel("Latent PC 1")
        axes[2].set_ylabel("Latent PC 2")
        axes[2].grid(True, linestyle=":")
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name or f"frame_{frame_idx:04d}_diagnostics.png")
        plt.savefig(save_path, dpi=120)
        plt.close(fig)
        return save_path
