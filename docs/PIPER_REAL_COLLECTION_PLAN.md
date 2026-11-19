# Piper 单臂抓取真机采集迁移清单

第一阶段只做单人、单手控制一台松灵 Piper：对准桌面物体、合爪、抬起、人工确认结果。保留现有 Panda 仿真和训练流水线，不把 Piper 原始数据混入 Panda 数据。本文中的新增目录、页面和启动参数均为待实现内容。

## 两路相机和部署位置

| 位置 | 职责 | 输出 |
|---|---|---|
| 操作电脑的浏览器 | 读取电脑摄像头，同一视频流同时供 MediaPipe 识别和原始人手录像；镜像只用于预览 | 手势与关键点、控制意图、无声人手视频 `hand.*` |
| 真机侧 Ubuntu | 运行采集服务、Piper 控制与反馈、场景相机采集；把真实场景预览回传浏览器 | 场景视频 `scene.*`、实测机器人状态、控制与录制事件 |

如果是两台电脑，Ubuntu 服务继续只监听本地，操作电脑通过 SSH 本地端口转发打开网页。摄像头仍由操作电脑上的浏览器读取，命令和录像走同源服务，不用把机械臂控制端口暴露在局域网上。如果操作者直接坐在真机 Ubuntu 主机前，直接打开本地页面。浏览器相机权限参见 [MediaDevices.getUserMedia](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)。

## 代码改动表

| 现有位置 | 怎么处理 | 要点 |
|---|---|---|
| [`collection/push_t/web/`](../collection/push_t/web/) 的 `single-arm-app.js`、`single-interaction-state.js` 和 `hand-measurement.js` | 以单臂页面为模板，新建 `collection/piper_single_pick/web/`；复用识别、手身份绑定、防抖、回中与日志 | 现有页面检查 `push_t`、写死 `widths_m:[0]`，并且不保存人手视频。新页面改为真机状态、场景预览、独立夹爪意图、录人手；不照搬 Push-T 的轴向和增益。沿用 MediaPipe 模型、WASM 和 worker 路由。 |
| [`collection/common/web/server.js`](../collection/common/web/server.js) | 补一组真机同源路由，例如 `/api/piper/…` | 健康、控制、场景预览和人手录像上传；控制与视频分开排队，视频拥塞不能堆积运动命令。保留已有 `/api/dual/…` 和本地访问限制。 |
| [`collection/cli.py`](../collection/cli.py)、[`collection/config.py`](../collection/config.py)、[`tasks/registry.py`](../tasks/registry.py)、[`tasks/stages.py`](../tasks/stages.py) | 保持 `python -m collection` 为正式入口，增加显式的仅采集硬件任务 `piper_single_pick` 和 Ubuntu 配置 | 现有配置含 Windows 绝对路径，任务注册要求仿真 XML、mesh 和 hooks，录制配置也依赖仿真相机。硬件任务单独校验，不伪造 XML 或仿真 hook；已有 Panda 任务启动不变。 |
| [`simulation/mujoco/single_arm/task_controller.py`](../simulation/mujoco/single_arm/task_controller.py) | 真机不复用这套 Panda 控制器，新增 `collection/piper_single_pick/robot.py` | 接已验证的 Piper 驱动，只在适配层换算单位和坐标。首轮姿态固定；从实测末端位置建立运动基准，先验证每轴方向、工具末端到法兰偏移及夹爪方向。区分浏览器请求、经限幅的下发目标和真实反馈。 |
| [`simulation/mujoco/common/teleop_service.py`](../simulation/mujoco/common/teleop_service.py) | 不直接用 MuJoCo Recorder；新增真机 `service.py`、`scene_camera.py` 和 `recorder.py` | 复用开始、保存成功、保存失败和放弃的交互语义；另写真机服务、相机采集和时间轴。仿真 `qpos`、快照渲染、随机重置、物体接触成功判据均不适用。真机页面的“下一轮”不自动移动机械臂。 |
| [`tasks/data_schema.py`](../tasks/data_schema.py) | 单独版本化 Piper 原始记录，不改 Panda S9/A7 或训练入口 | 写实测六关节角、实测夹爪开度（驱动反馈确认后）、末端反馈和另存的命令目标；字段缺失显式标记。场景 RGB 是机器人观测，人手视频用于审核及后续标签对齐。 |

## 首轮控制与采集约定

- **动作**：张掌两秒绑定指定单手，`ILoveYou` 控制 XY，张掌控制 Z；换模式或恢复先回中建立基准。夹爪与移动分开：先用独立按钮验证开合，再接两个独立手势，例如 `Thumb_Down` 合爪、`Thumb_Up` 开爪。以现有模型实测识别为准；持续举同一手势只触发一次，不边切换边移动。绑定张掌绝不触发开爪。[MediaPipe Web 识别类别](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer/web_js)
- **真机保护**：启动默认不使能、不发运动指令；现场确认急停可用后才允许人工使能。Ubuntu 端独立检查实际反馈、输入新鲜度、序号、工作范围、桌面最低高度、步长、速度和夹爪限制。暂停、断线、丢手或场景预览失效时丢弃积压目标，按已验证的 Piper 停止/保持策略停下；不自动开爪、不自动继续。物理急停不依赖浏览器或 SSH。先核对具体型号、固件、夹爪和驱动；已有可用 ROS 驱动就优先适配，否则评估松灵 SDK，不让两个进程同时控制同一个 CAN 接口。[松灵 Piper SDK](https://github.com/agilexrobotics/piper_sdk) · [松灵 Piper ROS](https://github.com/agilexrobotics/piper_ros)
- **录制**：人手、场景、手势、控制和反馈用同一 `episode_id`。Ubuntu 端用单调时钟组织数据；浏览器保留相对采集时间，估计跨机时钟偏移，记录视频 PTS 与掉帧/缺段信息。浏览器上传到达时间不是人手帧采集时间；分片间隔也不是精确帧时间。用两路同见的可见事件检查对齐；没验证逐帧对应前只标为片段对齐。[MediaRecorder 分片说明](https://developer.mozilla.org/en-US/docs/Web/API/MediaRecorder/dataavailable)
- **验收结果**：轻质物体能夹持离桌，并短暂停稳，由操作者标记成功；没抓住、脱落及中断单独标记。保存前确认两路视频可解码、机器人反馈和动作记录存在、会话一致；缺流不标为合格示范。原件放 `datasets/piper_single_pick/`，工程试录放 `.local/checks/`，不覆盖历史数据。

## 上传和上机顺序

1. **确认机器**：拿到 Ubuntu 的 SSH 地址、用户名和目标目录；确认 Ubuntu 版本、Piper 型号/固件、夹爪、现用驱动/CAN 接口，以及相机型号和当前输出方式（USB/V4L2、ROS 话题或厂商 SDK）。先做只读检查，不改驱动配置。
2. **先跑无硬件模式**：模拟反馈，验证分模式控制、丢手、网络断开、暂停/重连、夹爪手势重复触发隔离，以及两路录像保存和失败标记。再用已有单臂仿真回归核对旧任务不受影响。
3. **只传部署所需文件**：同步采集代码、Linux 配置模板、依赖锁文件及 MediaPipe 模型；不传仿真数据、训练权重、日志或 Windows 环境。依赖装在 Ubuntu 项目环境内，首次启动保持电机未使能，先看可读反馈和两路画面。
4. **在操作电脑打开转发后的网页**：若沿用网页端口 `8014`，示例 `ssh -N -L 127.0.0.1:8014:127.0.0.1:8014 <用户名>@<Ubuntu地址>`，再打开 `http://127.0.0.1:8014/piper_single_pick.html`。该页面要等迁移代码实现后才可用。
5. **现场分级验证**：急停和空载停止验证 → 无物体低速单轴、独立开合 → 验证丢手/断连后停止且不自动恢复 → 抓取轻质物体，保存一条工程试录并回看两路视频和状态。通过后再采正式示范。
