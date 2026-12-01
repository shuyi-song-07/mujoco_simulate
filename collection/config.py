"""Capture output options, independent of the registered physical task version."""
import json
import math
from tasks.registry import ROOT
from simulation.mujoco.dual_arm.training_camera import validate_recording_cameras


def recording_config(task):
    config = task.config()
    options = json.loads((ROOT / 'config/recording.json').read_text(encoding='utf-8'))
    if not isinstance(options, dict) or set(options) - {'cameras', 'post_success_seconds', '_help'} or 'cameras' not in options:
        raise ValueError('recording.json supports cameras, post_success_seconds and _help')
    recording = config['recording']
    # 新任务在 collection/<task_id>/recording.json 声明采集收尾，重启采集服务后生效。
    # 推动任务示例（可直接复制到上述 JSON 文件）：
    # {"success_tail_mode": "repeat_success_frame", "post_success_seconds": 1.0}
    # repeat_success_frame：任务报告 DONE 时即可保存，录制器用成功帧补齐指定时长。
    # live_placement：任务把物理达标信号交给 LiveSuccessTail.update，继续实录，录满才报告 DONE。
    # accepted_opening_goal_at_done：双臂在 DONE 后继续执行已接受的开爪目标，录制至收尾结束。
    # 省略 post_success_seconds 时使用 config/recording.json 的默认仿真秒数。接入步骤见 docs/ADD_TASK.md 的“任务的采集收尾”。
    task_options = ROOT / 'collection' / task.id / 'recording.json'
    if task_options.is_file():
        policy = json.loads(task_options.read_text(encoding='utf-8'))
        if (not isinstance(policy, dict) or 'success_tail_mode' not in policy
                or set(policy) - {'success_tail_mode', 'post_success_seconds'}):
            raise ValueError(f'{task_options}: expected success_tail_mode and optional post_success_seconds')
        if policy['success_tail_mode'] not in ('live_placement', 'repeat_success_frame', 'accepted_opening_goal_at_done'):
            raise ValueError(f'{task_options}: unknown success_tail_mode')
        options.update(policy)
        recording['success_tail_mode'] = policy['success_tail_mode']
    tail = options.get('post_success_seconds', 0.)
    if isinstance(tail, bool) or not isinstance(tail, (float, int)) or not math.isfinite(tail) or not 0 <= tail <= 2:
        raise ValueError('post_success_seconds must be a finite number in [0, 2] seconds')
    recording['post_success_seconds'] = float(tail)
    recording['cameras'] = options['cameras']
    validate_recording_cameras(config)
    # The full resulting config and its hash are frozen in every recording.
    # Do not alter task_binding: output view selection is not a physics change.
    return config
