"""DINOv3 feature map adapter for the existing ACT Joiner / input projection."""
from torch import nn
from training.vision.dinov3 import DINOv3Backbone
from .official.backbone import Joiner
from .official.position_encoding import PositionEmbeddingSine


class DenseBackbone(nn.Module):
    def __init__(self, config, *, load_pretrained=True):
        super().__init__()
        self.body = DINOv3Backbone(config.vision, config.backbone_weights,
                                   load_pretrained=load_pretrained)
        self.num_channels = self.body.num_channels

    def forward(self, images):
        return {"0": self.body(images)}


def build_backbone(config, *, load_pretrained=True):
    body = DenseBackbone(config, load_pretrained=load_pretrained)
    joined = Joiner(body, PositionEmbeddingSine(config.hidden_dim // 2, normalize=True))
    joined.num_channels = body.num_channels
    return joined
