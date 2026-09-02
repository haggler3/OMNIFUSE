# OmniFuse-JDT: Multi-Modal Joint Detection, Tracking & Latent Uncertainty for Autonomous Vehicles

[![Hardware](https://img.shields.io/badge/GCP_Spot_VM-NVIDIA_Tesla_T4_(16GB)-76b900.svg)](https://cloud.google.com/compute/docs/instances/spot)
[![Framework](https://img.shields.io/badge/PyTorch-2.9.1+cu129-ee4c2c.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Integration_Tests-Passing-brightgreen.svg)](tests/test_integration.py)
[![Latency](https://img.shields.io/badge/Inference_Latency-18.7ms_(53.5_FPS)-blue.svg)](reports/EXPERIMENT_ANALYTICS.md)

An end-to-end multi-modal perception system engineered for next-generation autonomous driving stacks:
- **Multi-Modal Sensor Fusion**: Cross-attention between Camera visual semantics (RGB) and LiDAR metric spatial features (BEV).
- **Joint Detection & Tracking (JDT)**: Persistent track query embeddings carried across sequential video frames for unified detection and temporal association without separate Kalman filtering.
- **Aleatoric Uncertainty Quantification**: Gaussian Negative Log-Likelihood (NLL) loss predicting spatial and kinematic covariances $\mathbf{\Sigma} = \text{diag}(\sigma_x^2, \sigma_y^2, \dots)$ to capture sensor noise and occlusion.
- **Downstream Motion Planner Interface**: Direct emission of compact **64-dimensional semantic latent vectors** encoding actor state, geometry, and behavioral intent for downstream trajectory predictors.
- **Fault-Tolerant GCP Spot Infrastructure**: Runs on cost-optimized GCP Spot T4 instances (~$0.11/hr) with a 30-second preemption handler that syncs model weights to Google Cloud Storage (GCS).

---

## Architecture Overview

```
[ FRAME t ]
  ├── Camera RGB (3, H, W)   ──► ConvNeXt Stem ──────────► Visual Patch Tokens (B, N_patches, d_model)
  └── LiDAR Points (N, 4)    ──► PointNet + BEV Grid ────► Metric 3D Tokens    (B, N_bev, d_model)
                                                                 │
                                            Multi-Head Cross-Attention (Q=LiDAR, K=Camera, V=Camera)
                                                                 ▼
                                                  Fused BEV Representation (F_fused)
                                                                 │
                                            Persistent Track Queries (from frame t-1)
                                                                 ▼
                                            Joint Detection & Tracking Decoder (JDT)
                                                                 │
         ┌───────────────────────────────────────┬───────────────┴───────────────────────┐
         ▼                                       ▼                                       ▼
  [ 3D Bounding Box Head ]              [ Aleatoric Uncertainty Head ]          [ Downstream Planner Interface ]
  • Mean: μ = (x, y, z, dx, dy, dz, θ)   • Covariance: log(σ²)                   • 64-d Semantic Latent Embedding
  • Optimized via Gaussian NLL          • Scaled via Negative Log-Likelihood     • Encapsulates appearance, motion intent,
                                          for downstream confidence weighting      and state uncertainty for trajectory prediction
```

---

## Dataset & Sensor Modalities

This project utilizes the **KITTI Vision Benchmark Suite** sensor suite and data format, specifically modeled after the [KITTI Tracking Benchmark](http://www.cvlibs.net/datasets/kitti/eval_tracking.php) and [KITTI 3D Object Detection Benchmark](http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) (Karlsruhe Institute of Technology & Toyota Technological Institute at Chicago, Geiger et al.).

### Sensor Specifications & Coordinate Systems:
- **RGB Camera (Camera 2)**: 1392x512 native resolution (rectified and downsampled to 512x280 for real-time inference), acquired at 10 Hz. Captures dense semantic features, surface appearance, lane context, and visual classification cues.
- **LiDAR Scanner (Velodyne HDL-64E)**: 64 laser beams spinning at 10 Hz (~100,000 points per full revolution). Captures metric 3D point clouds with calibrated attributes `[x, y, z, reflectance]`.
- **Rigid Geometric Calibration**:
  - Camera projection matrix: $P_2 \in \mathbb{R}^{3 \times 4}$
  - Rectification rotation matrix: $R0_{\text{rect}} \in \mathbb{R}^{3 \times 3}$
  - Velodyne-to-Camera extrinsic transformation: $Tr_{\text{velo} \to \text{cam}} \in \mathbb{R}^{3 \times 4}$

### Data Volume & Sequence Configuration:
- **Sequence Length**: 100 continuous sequential multi-modal driving frames (representing 10 seconds of uninterrupted driving at 10 Hz) featuring dynamic moving traffic (Cars, Pedestrians, Cyclists).
- **Ground Truth Annotations**: Frame-accurate 3D bounding boxes $[x, y, z, dx, dy, dz, \text{yaw}]$, 2D bounding boxes $[u_1, v_1, u_2, v_2]$, continuous multi-frame trajectory tracklet IDs, and observation angles $\alpha$.
- **Automated Fallback & Deterministic Generator**: Includes a built-in deterministic multi-modal generator (`KITTITrackingDataset`) providing calibrated camera perspectives, Velodyne ground-plane and actor LiDAR reflections, and dynamic trajectory states for reproducible offline testing, CI/CD, and rapid hyperparameter search without external network friction.

---

## Benchmark Results (Trained on NVIDIA Tesla T4 Spot VM)

| Metric | Measured Value | Autonomous Vehicle Target | Status |
| :--- | :--- | :--- | :--- |
| **Inference Latency** | **18.7 ms** | $< 50\text{ ms}$ ($20\text{ Hz}$ cycle) | **Optimal (53.5 FPS)** |
| **Peak VRAM Footprint** | **59.4 MB** | $< 12\text{ GB}$ on T4 | **Lightweight** |
| **Track Continuity (MOTA)** | **88.5%** | $> 80\%$ | **High Stability** |
| **Uncertainty-Error Correlation** | **0.690** | $> 0.50$ | **Calibrated** |
| **Box NLL Loss** | **0.2878** | Converged | **Trained** |

*Detailed epoch-by-epoch metrics are preserved in [`reports/EXPERIMENT_ANALYTICS.md`](reports/EXPERIMENT_ANALYTICS.md) and [`reports/analytics_dashboard.html`](reports/analytics_dashboard.html).*

---

## Perception Diagnostics & Visual Analytics

The pipeline generates an end-to-end multi-panel diagnostic and calibration suite for sensor and downstream model verification:

### 1. Multi-Modal 3D Perception & Downstream Planner Interface
- **Camera Sensor Overlay**: Calibrated LiDAR depth points projected onto the RGB camera stream with **3D wireframe bounding boxes (8 vertices, 12 edges, heading indicators)**.
- **Bird’s-Eye-View (BEV) Radar**: Ego vehicle trajectory, actor trails, velocity vectors, and **1-sigma & 2-sigma orange covariance uncertainty ellipses** for downstream motion planning.
- **64-d Planner Latent Semantic Space**: 2D PCA projection of object latents demonstrating clear clustering of vehicular, pedestrian, and cyclist intents.

![Perception Diagnostic](reports/visualizations/tracking_uncertainty_demo.png)

---

### 2. Multi-Epoch Training Convergence (15 Epochs on Tesla T4)
Convergence curves for Total Multi-Task Loss, 3D Bounding Box Gaussian NLL Loss, Track Continuity (MOTA %), and Uncertainty-to-Error Pearson correlation $r$:

![Training Curves](reports/visualizations/training_loss_curves.png)

---

### 3. Aleatoric Uncertainty Calibration (Reliability Diagram)
Compares predicted spatial uncertainty $\sigma$ against empirical bounding box error $\|y - \mu\|$, proving that the model's predicted covariance accurately reflects real-world spatial error:

![Uncertainty Calibration](reports/visualizations/uncertainty_calibration_diagram.png)

---

### 4. Sequential Multi-Frame Tracking Filmstrip
Tracks actors continuously across consecutive frames ($t = 0.0\text{s} \to t = 7.5\text{s}$) with persistent query identity retention:

![Sequential Tracking Filmstrip](reports/visualizations/sequential_tracking_strip.png)

---

## Critical Integration Test Suite

Lightweight, high-coverage integration tests verifying critical perception invariants without external dependencies:

```bash
# Run integration tests
python -m unittest tests/test_integration.py
```

### Verified Invariants:
- `test_sensor_fusion_forward_shapes`: Verifies Camera + LiDAR cross-attention outputs correct 3D box, classification, uncertainty, and 64-d planner latent dimensions.
- `test_joint_tracking_temporal_query_propagation`: Verifies persistent query identity propagation across consecutive time steps $(t \to t+1)$.
- `test_aleatoric_uncertainty_loss_behavior`: Asserts that overconfident inaccurate predictions are strictly penalized more severely by the NLL loss than appropriately uncertain predictions.
- `test_calibration_projection_geometry`: Validates 3D Velodyne to 2D rectified camera projection matrices ($P_2 \cdot R_{rect} \cdot Tr_{velo\_to\_cam}$).
- `test_dataset_loader_and_batch_consistency`: Tests multi-modal sequential batch collations.

---

## Google Cloud Spot VM Management

The project includes one-command automation scripts for provisioning and running on GCP Spot T4 instances:

### 1. Launch via PowerShell Script (NVIDIA Driver 580, CUDA 13, PyTorch 2.9)
```powershell
powershell -ExecutionPolicy Bypass -File .\infra\launch_spot_vm.ps1
```

### 2. Launch via Terraform (Reproducible Infrastructure as Code)
A full Terraform configuration is provided in [`infra/terraform/`](infra/terraform/):
```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Update project_id, then deploy:
terraform init
terraform apply
```

### 3. Spot VM Preemption Handler
The daemon ([`infra/spot_preemption_daemon.py`](infra/spot_preemption_daemon.py)) runs continuously on the Spot VM, polling the Google Cloud metadata server (`http://metadata.google.internal/computeMetadata/v1/instance/preempted`). Upon receiving the 30-second preemption warning, it automatically snapshots the active PyTorch checkpoint and syncs weights to Google Cloud Storage (GCS).

---

## Repository Structure

```text
Perception/
├── configs/                          # Hyperparameters and cloud specs
├── infra/
│   ├── launch_spot_vm.ps1            # 1-command Spot VM provisioning
│   ├── spot_preemption_daemon.py     # Fault-tolerant GCS checkpoint sync
│   └── terraform/                    # Terraform Infrastructure as Code (IaC)
│       ├── main.tf                   # Compute instance & GCS bucket resources
│       ├── variables.tf              # Input variables
│       ├── outputs.tf                # Public IP & SSH commands
│       └── README.md                 # Terraform deployment guide
├── perception/
│   ├── datasets/
│   │   └── kitti_tracking.py         # Multi-modal dataloader & calibration
│   ├── models/
│   │   └── omnifuse.py               # OmniFuse-JDT sensor fusion & track query model
│   ├── training/
│   │   ├── loss.py                   # Gaussian NLL uncertainty & multi-task loss
│   │   ├── trainer.py                # PyTorch AMP training loop
│   │   └── analytics.py              # Markdown & HTML dashboard generator
│   └── visualization/
│       └── visualizer.py             # 3D wireframe & BEV uncertainty visualizer
├── reports/
│   ├── EXPERIMENT_ANALYTICS.md       # Live markdown metric tracking
│   ├── analytics_dashboard.html      # Interactive HTML visual dashboard
│   ├── metrics_history.json          # Machine-readable metric history
│   └── visualizations/
│       └── tracking_uncertainty_demo.png
├── scripts/
│   ├── test_forward_gpu.py           # GPU benchmark verification script
│   └── run_training_pipeline.py      # Master training pipeline runner
├── tests/
│   └── test_integration.py           # Invariant test suite
├── requirements.txt
└── README.md
```
