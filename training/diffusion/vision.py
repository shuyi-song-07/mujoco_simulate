"""DINOv3 dense features -> original DP spatial keypoints / feature projection."""
from torch import nn
from robomimic.models.base_nets import SpatialSoftmax
from training.vision.dinov3 import DINOv3Backbone


class DINOv3VisualCore(nn.Module):
    def __init__(self, config, image_shape, *, load_pretrained=True):
        super().__init__()
        self.backbone = DINOv3Backbone(config.vision, config.backbone_weights,
                                       load_pretrained=load_pretrained)
        _, h, w = image_shape
        self.pool = SpatialSoftmax(input_shape=(384, (h + 15) // 16, (w + 15) // 16),
            num_kp=config.spatial_keypoints, temperature=config.spatial_temperature,
            learnable_temperature=False, noise_std=0., output_variance=False)
        self.projection = nn.Linear(config.spatial_keypoints * 2, config.feature_dim)

    def forward(self, images):
        return self.projection(self.pool(self.backbone(images)).flatten(1))
