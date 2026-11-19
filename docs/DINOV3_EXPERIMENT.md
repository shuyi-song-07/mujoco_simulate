# DINOv3 冻结视觉主干实验

本轮只在 `paperA` 接入 DINOv3 ViT-S/16。统一实验名为 `dinov3_vits16_frozen`，ACT/DP 的 `variant=baseline` 表示沿用原动作学习损失、不启用手势等辅助监督。该名字不代表这是原来的 ResNet18 实验。`papera_ssy` 独立工程没有随本轮修改。

## 文件与职责

| 文件 | 用途 |
|---|---|
| `training/vision/config.py` | 视觉配置、实验标识、权重与源码来源、依赖版本检查 |
| `training/vision/dinov3.py` | 两种策略共用的 timm 模型加载、归一化、补边、patch 特征提取和冻结 |
| `training/vision/requirements.txt` | 可选视觉实验依赖，不替换现有 Torch |
| `training/act/vision.py` | 384通道图像特征接入原ACT Joiner、位置编码和可训练的输入投影 |
| `training/diffusion/vision.py` | 384通道图像特征接入 SpatialSoftmax 和可训练的64维投影 |
| `config/experiments/dinov3_vits16_frozen/act.json` | ACT完整实验配置 |
| `config/experiments/dinov3_vits16_frozen/diffusion.json` | DP完整实验配置 |
| `assets/models/dinov3_vits16/model.safetensors` | 预训练起点，约82.4 MiB，忽略Git提交 |
| `assets/models/dinov3_vits16/SOURCE.json` | 模型名称、仓库revision、各文件SHA256、预处理与许可证 |
| `assets/models/dinov3_vits16/config.json`、`LICENSE.md` | 原始上游权重配置与许可证副本 |

ACT/DP共用视觉实现，各自实例化、各自训练。原有ResNet18配置不带`model.vision`，继续走原图像分支。新视觉实验沿用原训练入口、Pack读取器、ACT L1+KL、DP去噪损失与EMA，以及任务物理执行器和成功判据。

## 网络与图像接口

输入仍为现有RGB观察和真实机器人状态，不加入手势推理输入。DINOv3型号为`vit_small_patch16_dinov3.lvd1689m`，timm固定`1.0.22`，384维特征、patch16、1个CLS和4个register token。取最后归一化后的patch token，按原网格重排为`[B,384,Hpatch,Wpatch]`，不使用CLS作为唯一视觉输入。

原图640×480不缩成256×256。ACT输入完整画面，得到30×40个patch。DP保持原472×632随机裁剪（评估时沿用原中心裁剪）；对裁剪后的图像只在右/下复制边缘像素，补到480×640以满足patch16。没有丢掉最后不足16像素的部分，也没有加入额外缩放。补边仍是本实验显式预处理差异；空间汇总使用补齐后的网格。

DINOv3内部只归一化一次：RGB先处于[0,1]，再按均值[0.485,0.456,0.406]与标准差[0.229,0.224,0.225]处理。ACT在DINO分支跳过外部归一化；DP在DINO分支跳过原来的`2*x-1`。原ResNet18分支保留原行为。

冻结覆盖DINOv3 encoder全部参数；调用外层`train()`后encoder仍保持`eval()`。前向使用`no_grad()`，适配层继续获得正常梯度。ACT投影为384→hidden_dim（默认512），DP使用32个空间关键点、投影为feature_dim（默认64）。当前配置拒绝同时开启辅助监督或悄悄改成其他视觉型号/解冻方案。

## 环境与资源

复用`config/environments.json`中的`paperA_train`环境。新增timm依赖，不升级Torch/torchvision。可在已有兼容环境中安装：

```powershell
$train = (Get-Content config/environments.json -Raw -Encoding UTF8 | ConvertFrom-Json).training_python
& $train -m pip install -r training/vision/requirements.txt
```

预训练权重固定在Hugging Face仓库`timm/vit_small_patch16_dinov3.lvd1689m`的revision `3bf4720a82ec2066db88137180ff1f83a675cef0`。模型SHA256为`2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040`。部署到服务器时复制整个`assets/models/dinov3_vits16`目录和新代码，校验SOURCE记录。模型构造和训练过程不自动联网下载。

来源：[timm模型](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)、[DINOv3官方仓库](https://github.com/facebookresearch/dinov3)。模型权重遵循随附DINOv3许可证，不能用timm代码许可证代替权重许可证。

## 启动、恢复与评估

以下是命令模板，正式训练需要选定真实任务和Pack；本轮工程验证不启动正式长训练。以托盘任务为例：

```powershell
Set-Location 'D:/轻量化数据采集/paperA'
$train = (Get-Content config/environments.json -Raw -Encoding UTF8 | ConvertFrom-Json).training_python
$task = 'tray_to_platform'
$pack = '<已核验的全量训练Pack绝对路径>'

& $train -m training --task $task --model act --variant baseline --pack $pack --config config/experiments/dinov3_vits16_frozen/act.json
& $train -m training --task $task --model diffusion --variant baseline --pack $pack --config config/experiments/dinov3_vits16_frozen/diffusion.json
```

两条命令表示两次独立训练，按GPU资源先后安排。配置目前从现有默认baseline复制：ACT60k、DP100k、batch16、FP32；其他策略超参数沿用对应默认配置。若要与某个实际已完成的baseline比较，先核对该run冻结的配置/预算/Pack/训练seed，而不是只看默认JSON或文件名。配置文件只在被`--config`选中时生效。

输出为`outputs/training/<task>/act|diffusion/dinov3_vits16_frozen/<run_id>/`。旧实验保持原位置。

```powershell
$run = '<本次DINOv3训练目录>'
# 按实际算法选择act或diffusion；恢复时不再传新的实验配置。
& $train -m training --task $task --model act --resume "$run/checkpoints/last.pt"

& $train -m rollout --task $task --run $run --checkpoint last --mode check
& $train -m rollout --task $task --run $run --checkpoint last --mode preview --device cuda --headless --seed 910001 --max-seconds 10
```

正常完成固定预算后才能正式评估Last。DP使用Last中的EMA，ACT/DP继续用各自已冻结的动作执行设置。正式50例继续使用`RUN_PIPELINE.md`中的统一prepare/batch协议。新默认评估输出为`outputs/rollout/<task>/act|diffusion/dinov3_vits16_frozen/<evaluation_id>/`，显式`--output`仍有效。

完整checkpoint包含冻结视觉参数、适配层和策略参数，恢复/rollout可直接加载，不重新读取初始化权重；仍需要匹配的源码、timm版本和原任务/Pack记录。新训练则必须提供本地预训练权重。不能将已完成的ResNet18 checkpoint当成DINOv3的续训点。

## 对照解释与工程验证

这轮检验的是“预训练且冻结的DINOv3视觉编码方案”。相比原DP随机初始化ResNet18，还涉及预训练和冻结方式的差异；相比原ACT，还涉及主干结构、空间特征密度与冻结方式。因此不能仅凭一次提升断言是某一个因素单独造成。保持数据、动作学习目标、任务判据与对应评估协议一致，后续再独立比较微调和辅助loss。

专项回归：`python -m unittest tests.papera.test_dinov3_backbone tests.papera.test_dinov3_policy_integration -v`。主回归入口仍为`tests/run_regressions.py`。工程记录位于`.local/checks/dinov3_20261119/`；短训练/短rollout只验证通路，不代表正式成功率。

2026-11-19本地验收记录：主回归730项中727项通过、3项跳过，采集环境112项全部通过。修改前后的ResNet18 ACT/DP在固定随机种子下，初始化参数和预测逐项一致，旧state_dict可严格加载；原baseline配置文件SHA256未变。

两条DINOv3链路均完成脚本物理记录→Pack→GPU短训练→中断续训→Last检查→1秒无窗口rollout。短训练采用batch2和缩小的策略网络，仍使用真实预训练视觉权重与640×480图像；均训练3步，在第1步中断后恢复。仿真正常结束，无基础设施错误，任务结果为超时，不能作为成功率实验。

另用默认完整策略尺寸、batch16、FP32、640×480合成输入，在本机RTX5090完成单步更新检查：ACT峰值allocated显存约11.62 GiB，DP约4.93 GiB。该DP单步探测不含EMA副本和真实数据加载，不能视为正式训练显存/吞吐承诺。完整机器可读证据见`.local/checks/dinov3_20261119/validation.json`。
