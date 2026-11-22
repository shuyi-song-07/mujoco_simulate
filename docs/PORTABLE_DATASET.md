# 自动裁剪、观看与可独立使用的数据集

新采集原件保存到 `datasets_raw/<task_id>/<session>/`，自动裁剪后的完整版本保存到 `datasets/<task_id>/processed_<timestamp>/`。完整版本包含训练数组、保留帧 RGB、裁剪视频、原始帧映射、虚拟序列、冻结来源及种子清单。训练和 rollout 读取这些文件，不要求原始目录在线。

## 生成与观看

在工程根目录使用 `config/environments.json` 指定的训练 Python：

```powershell
$train = (Get-Content config/environments.json -Raw -Encoding UTF8 | ConvertFrom-Json).training_python
$task = 'h_frame_push_align'
& $train dataset/manage_dataset.py --task $task build --workers 2
& $train dataset/manage_dataset.py --task $task preview
```

`build` 顺序执行原件检查、自动裁剪、Prepared、Pack 及验证。只处理数据，不启动训练。原采集门槛存在受支持差异时显式添加 `--recorded-collection`；外部原生会话可用 `--source <完整原件根目录>`。裁剪失败或验证失败的版本不会被设为 CURRENT。

本地仍可双击 `dataset/PREVIEW-CURATION.cmd`，选择任务与已有处理版本。菜单不会重新裁剪。默认读取 `datasets/<task_id>/CURRENT.json` 的相对路径和 manifest 指纹；仅下载单个版本、未携带 CURRENT 时在菜单中明确选择版本，也可用 `preview --run <完整处理版本>` 指定版本。端口占用时菜单尝试后续端口，不终止旧服务。

页面只显示示范列表、原始/裁剪视频、真实帧计数、删留时间轴、逐帧定位及动作/状态的前帧、当前帧、差值。保留帧显示蓝色，删除帧显示灰色斜纹。原片缺失时仍可观看裁剪视频和读取数值；原始帧与处理后帧分别计数，删除帧不伪造裁剪后编号。硬序列边界两侧不计算连续帧差值。

原片只用于对照。新电脑上可额外传 `--raw-root <该任务原件根目录>`；没有原片时无需传此参数。生成裁剪数据仍需要完整原件，已经生成的数据集不需要再下载原件。

## 完整版本的内容

```text
datasets/<task_id>/
├─ CURRENT.json                     相对路径和所选 manifest 指纹
└─ processed_<timestamp>/
   ├─ manifest.json                 文件指纹、任务身份、帧数及版本
   ├─ build.json                    此次生成的参数与代码指纹
   ├─ prepared.manifest.json        冻结的来源、裁剪配置和数据关系
   ├─ split.json                    此版本实际训练/验证成员
   ├─ sources.json                  冻结采集 metadata 与采集种子清单
   └─ episodes/<episode_key>/
      ├─ arrays.npz                 状态、因果动作、标签与有效掩码
      ├─ rgb_oblique.npy            训练使用的保留帧 RGB
      ├─ videos/oblique.mp4          按同一保留帧顺序生成的观看视频
      ├─ frames.jsonl               原始逐帧证据与删留标记
      ├─ sequence.json              已认证的训练序列及硬边界
      ├─ diagnostics.json           对齐与序列核验结果
      └─ result.json                单条生成记录，用于构建恢复
```

MP4 是观看副本，模型仍使用 RGB 缓存，不从有损压缩视频重新提取训练图像。数组、视频、帧映射和序列由同一份保留索引生成；没有第二套前端裁剪规则。项目处理报告及中间 Prepared 仍在 `outputs/dataset/<task_id>/`。

`sources.json` 在构建时读取并核实实际原始 metadata，保存其原始 UTF-8 内容、哈希和逐条来源。种子清单包括所扫描采集范围内的已保存及失败/排除记录，rollout 用它避免复用已知采集初态。该清单是生成时的快照，之后新增的采集记录不会悄悄改变已有数据版本。原始绝对路径仅作追溯标识，运行读取使用包内相对路径。

## 分享、训练和 rollout

分享一个完整 `processed_<timestamp>` 目录即可；分享整个 `datasets` 则包含所有已放入的版本。不要只复制 MP4 或 NPZ。其他人还需要匹配的工程代码、任务模型资源、Python/CUDA 依赖及实验用预训练权重。数据独立可读不等于不同硬件上的训练数值会逐位一致。

```powershell
$selection = Get-Content "datasets/$task/CURRENT.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$pack = (Resolve-Path (Join-Path "datasets/$task" $selection.path)).Path
& $train dataset/manage_dataset.py --task $task verify-pack --pack $pack
& $train -c "import sys; from training.act.pack_data import prepare_pack; print(prepare_pack(sys.argv[1], check_hashes=False)['counts'])" $pack
& $train -m training --task $task --model diffusion --pack $pack --check-only
```

正式训练仍须明确给出 `$pack`。rollout 沿用原入口和权重选择规则，从该包内读取冻结场景、相机和采集种子，不回到原件目录。数据集可独立使用不代表旧训练 run 和 checkpoint 会自动重定位：它们仍校验已冻结的 Pack 路径与签名；复制既有训练运行到另一台机器属于单独的运行迁移，不通过修改数据集来绕过检查。完整复现实验还应分享训练配置、随机种子、评估 protocol；直接评估既有模型还需对应权重与运行记录。

## 旧数据与取消人工审核

### 未裁剪的历史单臂抓放数据

`pick_place_variation` 的历史导出采用“同一行观察对应同一行记录的末端目标”，并未记录下一控制 tick。使用 `import-recorded` 导入，不经过自动裁剪，也不把旧数据改称 Safe Stitch 的下一 tick 标签：

```powershell
& $train dataset/manage_dataset.py --task pick_place_variation import-recorded --source-pack <旧完整数据包> --source-raw <旧完整原始导出目录>
& $train dataset/manage_dataset.py --task pick_place_variation preview
```

新版本位于 `datasets/pick_place_variation/processed_import_<timestamp>/`。它保留所有帧和初始布局，将 `overview` 映射为统一的 `oblique` 输入；动作夹爪从 `0～255` 换算为本模型的 `0～0.10m`，实测 State 不变。完整原导出保存在包内 `source_dataset/`，包含异步人手日志和三路视频。名义视频时间与真实执行时间不可混为一谈；未知采集种子和控制 tick 保持未知。新版本使用当前 all-train 协议，旧 split 仅保存在来源信息中，不重写历史结果。

这是显式的 `papera-recorded-row-training-pack-v1` 数据契约。训练仍通过同一个 `verify/read_episode` 接口，ACT 和 DP 保留原模型与损失；连续动作窗口只在 Episode 尾部 Padding。原包中没有经过认证的辅助监督标签，导入不会生成新的手势标签。Rollout 使用包内冻结的场景重建参数，不依赖 `papera_ssy`；缺失的采集配置与 seed 意味着不能把它宣称为严格复现采集时的控制器。

对使用者而言，这个完整目录已经是处理好的可用数据。分享整个目录和匹配的工程代码即可，不再裁剪或重新构建 Pack。训练程序自动完成归一化、动作窗口、Padding 和 Batch，这些是模型读取操作，不是再次修改数据集。旧模型与旧训练运行不会自动变成新单位、新数据版本的实验结果。

人工审核网页、审核写入接口和 `review` 命令已取消。新 Prepared 只接受 `auto`，不读取 `reviews.json`；旧审核文件和旧 Pack 保留原状。配置中已经明确排除的 episode 继续排除。新正式包的 `training_ready=true` 表示自动流程与结构检查通过；工程包仍不能作为正式训练数据。这不是示范质量或模型成功率的保证。

新包保留格式兼容字段，增加 `storage_contract=papera-portable-dataset-v1`。旧包仍可由原读取器读取，但不会仅改一个标记就获得独立来源；需要从完整原件重新构建新版本。历史输出、权重及来源哈希不重写。`all-train`仅生成新成员划分，不会把缺少内嵌来源的旧包升级成独立包；新独立包重新划分后仍保留完整来源。

旧版 `datasets` 中的原件可先查看迁移计划：

```powershell
& $train -m dataset.migrate_storage
# 核对计划并关闭使用这些原件的采集/处理进程后再执行：
& $train -m dataset.migrate_storage --apply
```

迁移工具只识别原生会话目录，逐文件核对内容后移动到 `datasets_raw`，并在 `.local/dataset_path_aliases.json` 留下旧路径映射。该本机映射只帮助重新处理历史原件，不是新数据包的训练/rollout依赖。旧 Pack、外部导出及未识别目录不会自动搬动。

服务器保存完整原件时，在服务器运行同一个 `build`，随后下载需要的完整处理版本到本地 `datasets/<task_id>/` 即可观看。仅查看裁剪结果无需下载所有原片；需要原片对照时再同步对应原生会话。
