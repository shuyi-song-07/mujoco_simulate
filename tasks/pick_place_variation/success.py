"""Physical plate contact and stability, with separate released-success evidence."""
import numpy as np
from simulation.mujoco.common.recording_policy import LiveSuccessTail

CRITERION='legacy_physical_plate_support_stable'

def _minimum_open_percent(recording):
    # 新采集读取本任务 scene.json 的 recording 配置；旧采集没有此字段时沿用当时的 60%。
    percent = recording.get('success_min_open_percent', 60)
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError('success_min_open_percent must be an integer from 1 to 100')
    return percent

def collection_criterion(recording):
    mode = recording.get('success_tail_mode')
    if not mode:
        return CRITERION
    suffix = '_live_tail' if mode == 'live_placement' else ''
    return f'plate_support_open{_minimum_open_percent(recording)}{suffix}_v1'


class PlateMonitor:
    def __init__(self,config,*args,recording=None,**kwargs):
        self.params=config['scene']['pick_place']
        self.since=self.released_since=None
        recording = recording or {}
        self.criterion = collection_criterion(recording)
        self.minimum_open_percent = _minimum_open_percent(recording)
        self.live_tail = (LiveSuccessTail(recording['post_success_seconds'])
                          if recording.get('success_tail_mode') == 'live_placement' else None)

    def update(self,c):
        p=self.params; model,data=c.model,c.data
        cube=model.geom('object_geom').id; plate=model.geom('target_plate_geom').id
        touch=any({int(k.geom1),int(k.geom2)}=={cube,plate} for k in data.contact)
        height=float(data.geom_xpos[plate,2]+model.geom_size[plate,1]+model.geom_size[cube,2])
        dz=abs(float(data.geom_xpos[cube,2])-height)
        v=data.qvel[c.object_dof_adr:c.object_dof_adr+6]
        stable=bool(touch and dz<=p['height_tolerance_m'] and np.linalg.norm(v[:3])<=p['linear_speed_m_s'] and np.linalg.norm(v[3:])<=p['angular_speed_rad_s'])
        fingers=set.union(*c.finger_geoms['left'])
        contact=any(cube in (k.geom1,k.geom2) and fingers.intersection((k.geom1,k.geom2)) for k in data.contact)
        released=bool(data.ctrl[c.left.gripper_actuator_id]>=200 and c.state_vector()[-1]>=.06 and not contact)
        now=float(data.time)
        self.since=(now if self.since is None else self.since) if stable else None
        self.released_since=(now if self.released_since is None else self.released_since) if stable and released else None
        good=lambda t:t is not None and now-t>=p['stable_seconds']-1e-9
        success=good(self.since) and str(c.task_state)!='FAIL'
        opening_width = float(data.qpos[c.left.finger_qpos_indices].sum())
        opening_fraction = opening_width / c.left.max_gripper_width_m
        if self.criterion != CRITERION:
            success = success and opening_width >= c.left.max_gripper_width_m * self.minimum_open_percent / 100
        placement_time = None
        if self.live_tail is not None:
            success = self.live_tail.update(success, now,
                                            failed=str(c.task_state) == 'FAIL')
            if self.live_tail.status:
                placement_time = self.live_tail.status['success_time']
        return dict(success=success,task_success=success,physical_success=success,terminal=success or str(c.task_state)=='FAIL',
            released_success=good(self.released_since),gripper_released=released,touching_plate=touch,on_plate=stable,
            criterion=self.criterion,task_success_criterion=self.criterion,reason=c.failure_reason,
            measured_open_fraction=opening_fraction,placement_time=placement_time,
            target_error={'xy_m':float(np.linalg.norm(data.geom_xpos[cube,:2]-data.geom_xpos[plate,:2])),'z_m':dz})

def collection_success(contact_control,controller,*args):
    return controller.success_monitor.update(controller)

rollout_monitor=PlateMonitor
