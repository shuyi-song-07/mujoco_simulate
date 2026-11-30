import torch
import timm
from safetensors.torch import load_file
from torchvision.transforms import Normalize



class DINOEncoder(torch.nn.Module):

    def __init__(self):
        super().__init__()


        #创建DINO网络
        self.encoder = timm.create_model("vit_small_patch16_dinov3.lvd1689m",
            pretrained=False,
            dynamic_img_size=True,)
        #装载参数，加载参数
        weights = load_file("assets/models/dinov3_vits16/model.safetensors")
        # print(type(weights))        # 看它是什么类型
        # print(len(weights))        # 看有多少个参数条目
        # name = next(iter(weights))  # 取第一个条目的名称
        # print(name)
        # print(weights[name].shape) # 看这个参数张量的形状
        self.encoder.load_state_dict(weights)

        # 归一化，标准化
        self.normalize = Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    #网络调用
    def forward(self,images):
        # 归一化，标准化
        images = self.normalize(images)
        # 提取特征
        tokens = self.encoder.forward_features(images)
        #去掉特殊token，取出图像patch，然后排列成二维特征图
        patchs = tokens[:,5:,:]
        #交换维度
        patchs = patchs.transpose(1,2)
        #根据输入图片计算网格大小
        batch_size = images.shape[0]
        grid_height = images.shape[2]//16
        grid_width = images.shape[3]//16
        #排列成二维特征图
        freatures = patchs.reshape(batch_size, 384, grid_height, grid_width)
        return freatures

if __name__ == "__main__":
    model = DINOEncoder()
    model.eval()

    images = torch.rand(1, 3, 480, 640)

    with torch.no_grad():
        features = model(images)

    print(features.shape)