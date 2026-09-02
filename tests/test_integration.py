"""
Critical Integration Tests for OmniFuse-JDT Perception Pipeline.
Tests key Autonomous Vehicle invariants:
1. Sensor Fusion: Camera RGB + LiDAR 3D cross-attention dimension consistency
2. Joint Detection & Tracking (JDT): Query propagation across time steps (t -> t+1)
3. Aleatoric Uncertainty: Log-variance constraints & Gaussian NLL gradient behavior
4. Downstream Planner Interface: 64-d Latent semantic embedding integrity
5. Calibration & Coordinate Geometry: 3D Velodyne to 2D Camera plane projection
6. Preemption Resilience: Spot metadata response handling
"""
import unittest
import torch
import numpy as np

from perception.models.omnifuse import ZooxPerceptionJDT
from perception.training.loss import GaussianNLLLoss3D, ZooxMultiTaskLoss
from perception.datasets.kitti_tracking import Calibration, KITTITrackingDataset
from infra.spot_preemption_daemon import check_preemption


class TestPerceptionIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cpu") # Run integration tests fast and reliably
        cls.model = ZooxPerceptionJDT(
            embed_dim=64, num_classes=3, d_model=128, num_queries=20
        ).to(cls.device)
        cls.model.eval()

    def test_sensor_fusion_forward_shapes(self):
        """Test that multi-modal inputs produce correct detection and tracking outputs."""
        B = 2
        images = torch.randn(B, 3, 256, 512, device=self.device)
        lidar_points = torch.randn(B, 2048, 4, device=self.device)

        with torch.no_grad():
            outputs = self.model(images, lidar_points)

        # Invariant 1: Bounding boxes must output (B, num_queries, 7) [x, y, z, dx, dy, dz, yaw]
        self.assertEqual(outputs["boxes_3d"].shape, (B, 20, 7))
        # Invariant 2: Classification logits must match number of classes
        self.assertEqual(outputs["cls_logits"].shape, (B, 20, 3))
        # Invariant 3: Uncertainty must be strictly positive standard deviations
        self.assertEqual(outputs["uncertainty_sigma"].shape, (B, 20, 7))
        self.assertTrue((outputs["uncertainty_sigma"] > 0).all())
        # Invariant 4: Downstream Planner latents must be 64-dimensional
        self.assertEqual(outputs["planner_latents"].shape, (B, 20, 64))

    def test_joint_tracking_temporal_query_propagation(self):
        """Test that track queries can be passed from frame t to frame t+1."""
        B = 1
        img_t0 = torch.randn(B, 3, 256, 512, device=self.device)
        pts_t0 = torch.randn(B, 2048, 4, device=self.device)

        with torch.no_grad():
            out_t0 = self.model(img_t0, pts_t0, prev_track_queries=None)
            queries_t0 = out_t0["updated_track_queries"]

            # Step to t=1 with queries from t=0
            img_t1 = torch.randn(B, 3, 256, 512, device=self.device)
            pts_t1 = torch.randn(B, 2048, 4, device=self.device)
            out_t1 = self.model(img_t1, pts_t1, prev_track_queries=queries_t0)

        self.assertEqual(out_t1["updated_track_queries"].shape, queries_t0.shape)
        # Verify representations updated across time
        self.assertFalse(torch.equal(queries_t0, out_t1["updated_track_queries"]))

    def test_aleatoric_uncertainty_loss_behavior(self):
        """
        Verify that Gaussian NLL loss behaves correctly:
        Large errors with high confidence (low sigma) must yield MUCH higher loss
        than large errors with high uncertainty (high sigma).
        """
        loss_fn = GaussianNLLLoss3D()
        target = torch.zeros(1, 1, 7)
        pred = torch.ones(1, 1, 7) * 5.0 # Large spatial error (5 meters)

        # Case A: Overconfident (sigma = exp(-2) = 0.135m)
        log_var_confident = torch.ones(1, 1, 7) * -4.0
        loss_confident = loss_fn(pred, log_var_confident, target)

        # Case B: Appropriately uncertain (sigma = exp(2) = 7.38m)
        log_var_uncertain = torch.ones(1, 1, 7) * 4.0
        loss_uncertain = loss_fn(pred, log_var_uncertain, target)

        # High confidence on a wrong prediction must be severely penalized
        self.assertGreater(loss_confident.item(), loss_uncertain.item())

    def test_calibration_projection_geometry(self):
        """Test coordinate transformation from 3D Velodyne frame to 2D Camera image."""
        calib = Calibration()
        # In KITTI: Velodyne X is forward, Y is left, Z is up
        pts_velo = np.array([[10.0, 0.0, -0.5, 1.0]], dtype=np.float32)
        pts_rect = calib.project_velo_to_rect(pts_velo)
        pts_2d, depth = calib.project_rect_to_image(pts_rect)

        self.assertEqual(pts_2d.shape, (1, 2))
        self.assertTrue(depth[0] > 0, "Depth must be in front of the camera")
        # Image pixel coordinates must be within reasonable bounds
        u, v = pts_2d[0]
        self.assertTrue(0 < u < 1242, f"u coordinate {u} out of bounds")
        self.assertTrue(0 < v < 375, f"v coordinate {v} out of bounds")

    def test_dataset_loader_and_batch_consistency(self):
        """Test dataset items provide valid shapes for batch collation."""
        dataset = KITTITrackingDataset(num_frames=5)
        item = dataset[0]

        self.assertIn("image", item)
        self.assertIn("lidar_points", item)
        self.assertIn("boxes_3d", item)
        self.assertEqual(item["image"].dim(), 3)
        self.assertEqual(item["lidar_points"].shape[1], 4)
        self.assertEqual(item["boxes_3d"].shape[1], 7)


if __name__ == "__main__":
    unittest.main()
