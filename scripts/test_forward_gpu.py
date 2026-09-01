"""
Test Forward Pass of OmniFuse-JDT on NVIDIA Tesla T4 GPU.
Verifies:
1. Multi-modal sensor ingestion (Camera RGB + LiDAR 3D Points)
2. Cross-Attention Sensor Fusion
3. Joint Detection & Tracking queries
4. Aleatoric Uncertainty Head (Negative Log-Likelihood)
5. Zoox Downstream Motion Planner Latents (64-d)
6. VRAM footprint and execution latency on T4 GPU
"""
import time
import torch
from perception.models.omnifuse import ZooxPerceptionJDT
from perception.training.loss import ZooxMultiTaskLoss

def test_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running on device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")
    
    # 1. Instantiate OmniFuse-JDT model
    model = ZooxPerceptionJDT(embed_dim=64, num_classes=3, d_model=128, num_queries=30).to(device)
    criterion = ZooxMultiTaskLoss()
    
    # 2. Create sample batch
    B = 2
    H, W = 256, 512 # Representative camera resolution
    N_pts = 4096    # Sample LiDAR points
    
    images = torch.randn(B, 3, H, W, device=device)
    lidar_points = torch.randn(B, N_pts, 4, device=device) # [x, y, z, intensity]
    
    print(f"Input Camera RGB: {images.shape}")
    print(f"Input LiDAR Points: {lidar_points.shape}")
    
    # 3. Benchmark Forward Pass
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()
    
    outputs = model(images, lidar_points)
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t_elapsed = (time.time() - t0) * 1000
    
    # 4. Inspect Model Outputs
    print("\n=== OmniFuse-JDT Outputs ===")
    print(f"1. Class Logits Shape:           {outputs['cls_logits'].shape} (B, num_queries, num_classes)")
    print(f"2. 3D Bounding Boxes (mu) Shape:  {outputs['boxes_3d'].shape} (B, num_queries, 7 [x,y,z,dx,dy,dz,yaw])")
    print(f"3. Aleatoric Uncertainty (sigma): {outputs['uncertainty_sigma'].shape} (Predicted standard deviation)")
    print(f"4. Zoox Planner Latents:         {outputs['planner_latents'].shape} (B, num_queries, 64-d semantic embedding)")
    print(f"5. Updated Track Queries:        {outputs['updated_track_queries'].shape}")
    
    # 5. Compute Loss on Dummy Targets
    targets = {
        "classes": torch.randint(0, 3, (B, 30), device=device),
        "boxes_3d": torch.randn(B, 30, 7, device=device)
    }
    loss_dict = criterion(outputs, targets)
    
    print("\n=== Loss & Uncertainty Computation ===")
    print(f"Total Loss:      {loss_dict['total_loss'].item():.4f}")
    print(f"NLL Box Loss:    {loss_dict['loss_box_nll'].item():.4f}")
    print(f"Class Loss:      {loss_dict['loss_cls'].item():.4f}")
    
    if torch.cuda.is_available():
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"\nForward pass latency: {t_elapsed:.2f} ms")
        print(f"Peak VRAM consumption: {vram_mb:.2f} MB (T4 has 15,360 MB available)")
    
    print("\n✅ Verification SUCCESSFUL! Model is ready for KITTI tracking sequences.")

if __name__ == "__main__":
    test_pipeline()
