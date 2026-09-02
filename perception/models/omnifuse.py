"""
OmniFuse-JDT: Multi-Modal Joint Detection, Tracking & Latent Uncertainty Model
Engineered for AV Perception & Downstream Planning (Zoox Architecture).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleImageBackbone(nn.Module):
    """
    Extracts 2D visual semantics from Camera RGB images.
    Input: (B, 3, H, W) -> Output: (B, num_patches, d_model)
    """
    def __init__(self, d_model=128):
        super().__init__()
        # Lightweight convolutional stem + feature extractor (ConvNeXt-style)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=4), # (B, 32, H/4, W/4)
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=2, stride=2), # (B, 64, H/8, W/8)
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, d_model, kernel_size=2, stride=2), # (B, d_model, H/16, W/16)
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: (B, 3, H, W)
        feat = self.conv_stem(x) # (B, d_model, H', W')
        B, C, H_p, W_p = feat.shape
        tokens = feat.flatten(2).transpose(1, 2) # (B, H'*W', d_model)
        return self.proj(tokens)


class SimpleLiDARBEVBackbone(nn.Module):
    """
    Converts 3D LiDAR point clouds into a Bird's-Eye-View (BEV) representation.
    Input: (B, N_pts, 4) [x, y, z, intensity] -> Output: (B, N_bev, d_model)
    """
    def __init__(self, d_model=128, grid_size=(64, 64), x_range=(-30, 30), y_range=(-30, 30)):
        super().__init__()
        self.grid_size = grid_size
        self.x_range = x_range
        self.y_range = y_range
        
        # PointNet-style per-point feature encoder
        self.point_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
        )
        
        # BEV 2D Convolutional encoder
        self.bev_net = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, d_model, kernel_size=3, stride=2, padding=1), # Downsample BEV grid
            nn.BatchNorm2d(d_model),
            nn.ReLU()
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, points):
        """
        Approximate fast pillar/voxelization on GPU.
        points: (B, N_pts, 4)
        """
        B, N, _ = points.shape
        pt_feats = self.point_mlp(points) # (B, N, 64)
        
        # Adaptively pool points to exact grid dimensions regardless of input point count N
        H_g, W_g = self.grid_size
        target_pts = H_g * W_g
        pooled = F.adaptive_avg_pool1d(pt_feats.transpose(1, 2), target_pts) # (B, 64, H_g * W_g)
        pseudo_bev = pooled.view(B, 64, H_g, W_g)
        bev_out = self.bev_net(pseudo_bev) # (B, d_model, H_g/2, W_g/2)
        
        B, C, H_out, W_out = bev_out.shape
        bev_tokens = bev_out.flatten(2).transpose(1, 2) # (B, H_out*W_out, d_model)
        return self.proj(bev_tokens)


class ZooxPerceptionJDT(nn.Module):
    """
    End-to-End Multi-Modal Joint Detection, Tracking & Latent Uncertainty Model.
    
    1. Extracts 2D Image tokens & 3D LiDAR BEV tokens.
    2. Fuses them using Multi-Head Cross-Attention (LiDAR queries Camera).
    3. Maintains persistent Track Queries across frames for Joint Detection & Tracking (JDT).
    4. Predicts:
       - Classification logits (Car, Pedestrian, Cyclist)
       - 3D Bounding Box coordinates (x, y, z, dx, dy, dz, yaw)
       - Aleatoric Uncertainty log-variances log(sigma^2)
       - 64-d Semantic Latent Embedding for the downstream Zoox Motion Planner
    """
    def __init__(self, embed_dim=64, num_classes=3, d_model=128, num_queries=50):
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model
        
        # 1. Backbones
        self.img_backbone = SimpleImageBackbone(d_model=d_model)
        self.lidar_backbone = SimpleLiDARBEVBackbone(d_model=d_model)
        
        # 2. Cross-Attention Fusion: LiDAR BEV (Q) queries Camera (K, V)
        self.fusion_cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.norm_fusion = nn.LayerNorm(d_model)
        
        # 3. Persistent Track Queries & Decoder
        self.learned_track_queries = nn.Embedding(num_queries, d_model)
        self.track_self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.track_cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.norm_track = nn.LayerNorm(d_model)
        
        # 4. Heads (Zoox Downstream Interface)
        self.cls_head = nn.Linear(d_model, num_classes)
        self.box_head = nn.Linear(d_model, 7)              # [x, y, z, dx, dy, dz, yaw]
        self.uncertainty_head = nn.Linear(d_model, 7)      # log(sigma^2) for each attribute
        self.downstream_latent_head = nn.Linear(d_model, embed_dim) # 64-d Planner Latent

    def forward(self, images, lidar_points, prev_track_queries=None):
        """
        Args:
            images: Tensor (B, 3, H, W)
            lidar_points: Tensor (B, N_pts, 4)
            prev_track_queries: Tensor (B, num_queries, d_model) or None
        """
        B = images.size(0)
        
        # Step 1: Feature Extraction
        img_tokens = self.img_backbone(images)           # (B, N_patches, d_model)
        lidar_tokens = self.lidar_backbone(lidar_points) # (B, N_bev, d_model)
        
        # Step 2: Cross-Attention Sensor Fusion (LiDAR queries Camera)
        fused_tokens, _ = self.fusion_cross_attn(
            query=lidar_tokens,
            key=img_tokens,
            value=img_tokens
        )
        fused_bev = self.norm_fusion(lidar_tokens + fused_tokens)
        
        # Step 3: Joint Detection & Tracking Queries
        if prev_track_queries is None:
            queries = self.learned_track_queries.weight.unsqueeze(0).repeat(B, 1, 1)
        else:
            queries = prev_track_queries
            
        # Self-attention between track queries (prevent duplicate tracks)
        q_self, _ = self.track_self_attn(query=queries, key=queries, value=queries)
        queries = queries + q_self
        
        # Cross-attention into fused BEV representation
        q_cross, _ = self.track_cross_attn(query=queries, key=fused_bev, value=fused_bev)
        obj_embeddings = self.norm_track(queries + q_cross)
        
        # Step 4: Output Heads
        cls_logits = self.cls_head(obj_embeddings)
        box_preds = self.box_head(obj_embeddings)
        log_var = self.uncertainty_head(obj_embeddings)
        planner_latents = self.downstream_latent_head(obj_embeddings)
        
        return {
            "cls_logits": cls_logits,
            "boxes_3d": box_preds,
            "uncertainty_sigma": torch.exp(0.5 * log_var), # sigma = sqrt(variance)
            "log_variance": log_var,
            "planner_latents": planner_latents,
            "updated_track_queries": obj_embeddings
        }
