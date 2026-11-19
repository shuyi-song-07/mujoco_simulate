"""Pinned timm DINOv3, full-frame RGB -> normalized dense patch features.

No network I/O. Frozen parameters still belong to state_dict / full checkpoints.
Padding preserves the observed crop, including its last partial image patches.
"""
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .config import VisionConfig


class DINOv3Backbone(nn.Module):
    num_channels = 384
    patch_size = 16

    def __init__(self, config, weights=None, *, load_pretrained=True):
        super().__init__()
        self.config = VisionConfig(**config)
        import timm
        if version("timm") != self.config.timm_version:
            raise ValueError(f"Use timm=={self.config.timm_version} for this DINOv3 checkpoint")
        self.encoder = timm.create_model(self.config.model_name, pretrained=False,
                                         dynamic_img_size=True)
        if load_pretrained and weights is not None:
            from safetensors.torch import load_file
            path = Path(weights)
            if not path.is_file():
                raise FileNotFoundError(f"Local DINOv3 weights missing: {path}")
            self.encoder.load_state_dict(load_file(str(path)), strict=True)
        if self.encoder.num_features != 384 or self.encoder.num_prefix_tokens != 5:
            raise ValueError("Unexpected DINOv3 architecture")
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        # Parent policy.train() must not reactivate encoder training behavior.
        self.encoder.eval()
        return self

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError("DINOv3 expects [B,3,H,W] floating RGB in [0,1]")
        if not torch.isfinite(images).all() or (images < 0).any() or (images > 1).any():
            raise ValueError("DINOv3 expects finite RGB in [0,1], normalized exactly once internally")
        h, w = images.shape[-2:]
        images = F.pad(images, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")
        images = (images - self.mean) / self.std
        # no_grad, rather than inference_mode: trainable adapters may save these
        # outputs for their own backward pass.
        with torch.no_grad():
            tokens = self.encoder.forward_features(images)
            patches = tokens[:, self.encoder.num_prefix_tokens:]
            gh, gw = images.shape[-2] // 16, images.shape[-1] // 16
            return patches.transpose(1, 2).reshape(images.shape[0], 384, gh, gw).contiguous()
