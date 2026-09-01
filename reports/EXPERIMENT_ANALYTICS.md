# 🚗 Zoox Perception & Tracking Analytics Report
**Model**: `OmniFuse-JDT` (Camera + LiDAR Fusion) | **Target Hardware**: NVIDIA Tesla T4 (16GB Spot VM)

## 📊 Current Milestone Summary
- **Epochs Completed**: 3
- **Current Total Loss**: `0.8658`
- **Box NLL Loss**: `0.2878`
- **Classification Loss**: `0.2903`
- **Track Continuity**: `88.5%`
- **Uncertainty-Error Correlation**: `0.690`
- **Inference Latency**: `18.7 ms`
- **Peak VRAM**: `59.4 MB / 15,360 MB`

## 📈 Training Progress Table
| Epoch | Total Loss | Box NLL | Cls Loss | Track Continuity | Uncertainty Corr | Latency (ms) | VRAM (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5.2374 | 2.2921 | 0.6531 | 79.5% | 0.530 | 80.2 | 59.4 |
| 2 | 1.1682 | 0.4371 | 0.2941 | 84.0% | 0.610 | 18.6 | 59.4 |
| 3 | 0.8658 | 0.2878 | 0.2903 | 88.5% | 0.690 | 18.7 | 59.4 |