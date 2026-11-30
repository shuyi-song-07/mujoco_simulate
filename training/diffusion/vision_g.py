"""DP 视觉模块学习版：在 paperA 根目录运行本文件，输入为 640×480 RGB。"""

import torch
import timm
from safetensors.torch import load_file
from torchvision.transforms import Normalize
from robomimic.models.base_nets import SpatialSoftmax


class DINOEncoder(torch.nn.Module):
    """沿用我们刚刚写的编码器：图片 → DINO 空间特征图。"""

    def __init__(self):
        super().__init__()

        self.encoder = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m",
            pretrained=False,
            dynamic_img_size=True,
        )
        weights = load_file("assets/models/dinov3_vits16/model.safetensors")
        self.encoder.load_state_dict(weights)

        self.normalize = Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def forward(self, images):
        images = self.normalize(images)
        tokens = self.encoder.forward_features(images)
        patches = tokens[:, 5:, :]
        patches = patches.transpose(1, 2)

        batch_size = images.shape[0]
        grid_height = images.shape[2] // 16
        grid_width = images.shape[3] // 16
        features = patches.reshape(batch_size, 384, grid_height, grid_width)
        return features


class DPVisualEncoder(torch.nn.Module):
    """学习当前 DP 的接法：DINO → 空间特征点 → 线性投影。"""

    def __init__(self):
        super().__init__()

        # 1. 图片 → [B, 384, 30, 40]
        self.backbone = DINOEncoder()

        # 2. 内部先用 1×1 卷积生成32张响应图，再计算32个平均坐标。
        self.pool = SpatialSoftmax(
            input_shape=(384, 30, 40),
            num_kp=32,
            temperature=1.0,
        )

        # 3. 32×2个坐标 → 64个新的视觉特征数值。
        self.projection = torch.nn.Linear(64, 64)

    def forward(self, images):
        features = self.backbone(images)          # [B, 384, 30, 40]
        points = self.pool(features)              # [B, 32, 2]
        vector = points.flatten(start_dim=1)      # [B, 64]
        visual_features = self.projection(vector) # [B, 64]
        return visual_features


# 直接运行本文件时执行下面的示例；被其他文件导入时不执行。
if __name__ == "__main__":
    model = DPVisualEncoder()
    model.eval()

    # 模拟图片已经在0～1，不用再次除以255。
    images = torch.rand(1, 3, 480, 640)
    with torch.no_grad():
        visual_features = model(images)

    print("输入图片：", images.shape)
    print("输出视觉特征：", visual_features.shape)
    # 此处只演示前向计算。空间压缩层和线性层尚未经过任务训练。
