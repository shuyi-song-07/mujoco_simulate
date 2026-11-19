"""Single-hand placement using guarded Paper A inputs and the recorded Panda IK."""
import copy
import math
from types import SimpleNamespace

import mujoco
import numpy as np

from simulation.mujoco.single_arm.task_controller import SingleArmTaskController, PushContact
from simulation.mujoco.dual_arm.panda_arm_controller import matrix_to_rpy, rpy_to_matrix
from simulation.mujoco.dual_arm.task_states import ControlMode, GripperLatch, TaskState
from simulation.mujoco.dual_arm.task_metrics import DualArmMetrics
from .scene import create_model, Layout
from .success import PlateMonitor
from .ik import apply_cartesian_action

VERSION='single-panda-pick-v1'
POLICY='palm_fist_level_v2'

class PickContact(PushContact):
    def status(self):
        c=self.controller
        w=c.left.gripper_status()
        active=not c.paused
        opening=active and c.interaction_mode=='Z_OPEN'
        grasp=bool(all(c.contacts.get('left_fingers',[])) and len(c.contacts.get('left_fingers',[]))==2)
        direction=float(np.sign(w['goal_width_m']-w['command_width_m']))
        values=dict(grasp_stable=grasp,stable_grasps=grasp,interaction_modes=c.interaction_mode,
            interaction_mode_event_id=c.mode_event_id,release_intent=opening,release_executed=c.release_event is not None,
            release_opening=c.release_event is not None and direction>0,release_armed=False,release_progress_s=0.,
            release_intent_event_id=c.mode_event_id if opening else None,release_event_id=c.release_event,
            release_cycle_state='OPENING' if c.release_event else 'IDLE',release_reentry_pending=False,
            aperture_direct_enabled=False,operation_hold_width_m=None,hold_width_m=None,rate_interrupted_release_hold=False,
            gripper_rate_enabled=active and direction!=0,gripper_rate_direction=direction,
            gripper_goal_width_m=w['goal_width_m'],gripper_command_width_m=w['command_width_m'])
        return dict(state='LEFT_GRASP' if grasp else 'FREE',control_protocol=self.protocol,
            gripper_trigger_policy=POLICY,policy_contract_version='gesture-level-mode-policy-v2',
            ever_dual=False,released=c.release_event is not None,
            support_surface=c.support_surface,support_ready=c.support_force_n>.01,support_force_n=c.support_force_n,
            contact_forces_n={'left':list(c.finger_forces)},**{k:{'left':v} for k,v in values.items()})

class PickController(SingleArmTaskController):
    def __init__(self,config,model=None,data=None):
        super().__init__(config,create_model(config) if model is None else model,data)

    def reset(self,seed=0):
        self.seed=int(seed)
        mujoco.mj_resetData(self.model,self.data)
        self.layout=Layout(self.model,self.data,self.config)
        self.initial_state=self.layout.sample(self.seed)
        self.initial_state.update(config_hash=self.config_hash,arm_order=['left'],
            base_transforms={'left':{'position':[0.,0.,0.],'quaternion_wxyz':[1.,0.,0.,0.]}},
            task_frame={'position':[0.,0.,0.],'quaternion_wxyz':[1.,0.,0.,0.]})
        self.target_position=np.asarray(self.initial_state['target_position'])
        self.target_yaw=0.
        a=self.left
        a.reset()
        width=a.max_gripper_width_m
        self.data.qpos[a.finger_qpos_indices]=width/2
        a.gripper_requested_width_m=a.gripper_goal_width_m=width
        a._write_gripper_width(width)
        mujoco.mj_forward(self.model,self.data)
        self.ik=SimpleNamespace(model=self.model,data=self.data,action_data=a.ik_data,base_id=a.base_id,
            hand_id=self.model.body('left_hand').id,gripper_yaw_actuator_id=a.yaw_actuator_id,
            gripper_yaw_qpos_address=a.yaw_qpos_index,gripper_yaw_joint_id=a.yaw_joint_id,
            initial_hand_rotation_in_base=a.fixed_rotation.copy(),jacp=a.jacp,jacr=a.jacr,
            args=SimpleNamespace(max_joint_target_lead=self.config['control']['max_joint_target_lead_rad']))
        self.task_state=TaskState.PREGRASP; self.control_mode=ControlMode.IDLE
        self.gripper_latch=GripperLatch.OPEN
        self.paused=False;self.pause_reason=self.failure_reason=None
        self.interaction_mode='HOLD';self.mode_event_id=self.release_event=None
        self.hand_state={};self.telemetry={};self.metrics=DualArmMetrics()
        self.success_monitor=PlateMonitor(self.config);self.contact_control=PickContact(self)
        self.success_tail=self.last_action_result=self.last_gripper_event=None
        self.gripper_event=False; self._seen_event_ids=set();self._last_sent_at=-math.inf
        self._task_started_at=self._last_command_sim_time=None;self._physics_remainder=0.
        self.user_delta={'left':[0.,0.,0.]};self.ee_speeds=[0.]
        self._update_contacts()
        self.success_result=self.success_monitor.update(self)
        return self.get_status()

    def snapshot(self):
        snap = super().snapshot()
        snap['box_half_sizes_m'] = [item['half_size_m'] for item in self.initial_state['layout']]
        return snap

    def restore_render_layout(self, snapshot):
        sizes = snapshot.get('box_half_sizes_m')
        if sizes is None or len(sizes) != 1 + len(self.layout.distractor_ids):
            raise ValueError('Single-arm placement snapshot has no complete box geometry')
        for body, half in zip([self.object_id, *self.layout.distractor_ids], sizes, strict=True):
            geom = int(self.model.body_geomadr[body])
            if self.model.geom_size[geom, 0] != half:
                self.layout._set_box_half_size(body, geom, float(half))

    def _update_contacts(self):
        super()._update_contacts()
        table_force=self.support_force_n
        plate=self.model.geom('target_plate_geom').id
        support=0.;force=np.zeros(6)
        for i,k in enumerate(self.data.contact):
            if {k.geom1,k.geom2}=={plate,self.object_geom_id}:
                mujoco.mj_contactForce(self.model,self.data,i,force)
                support+=max(0.,float(force[0]))
        self.support_surface='plate' if support>0 else 'table' if table_force>0 else None
        self.support_force_n+=support
        self.contacts['support_force_n']=self.support_force_n

    def _pose_target(self,xyz,rpy):
        a=self.left
        target=a.apply_limits(np.asarray(xyz))
        apply_cartesian_action(self.ik,np.r_[target,rpy,0.],max_xyz_step_m=.01,max_joint_step_rad=.03,max_yaw_step_rad=.02)
        ik=a.ik_data
        ik.qpos[:]=self.data.qpos
        ik.qpos[a.qpos_indices]=self.data.ctrl[a.actuator_ids]
        ik.qpos[a.yaw_qpos_index]=self.data.ctrl[a.yaw_actuator_id]
        mujoco.mj_forward(self.model,ik)
        a.command_position=ik.xpos[self.ik.hand_id].copy()
        a.command_rotation=ik.xmat[self.ik.hand_id].reshape(3,3).copy()

    def _submit_delta(self,delta):
        self._pose_target(self.left.command_position+delta,matrix_to_rpy(self.left.command_rotation))
        return True

    def apply_command(self, payload, now_ms=None):
        if isinstance(payload, dict) and payload.get('command') == 'metric_action':
            return self.apply_action(payload.get('action'), payload.get('schema_version', VERSION))
        return super().apply_command(payload, now_ms=now_ms)

    def _result(self,accepted,reason=None,requested=None,modes=None):
        if accepted and modes is not None and requested is not None:
            mode=self.interaction_mode
            if mode=='Z_OPEN':
                if self.release_event is None and all(self.contacts['left_fingers']):
                    self.release_event=self.mode_event_id
                self.left.set_gripper_width(self.left.max_gripper_width_m)
            elif mode=='Z_CLOSE':
                self.release_event=None;self.left.set_gripper_width(0.)
            else:
                self.release_event=None;self.left.hold_gripper()
            reason=None
            self.start_task_timer()
        out=super()._result(accepted,reason,requested,modes)
        out.update(gripper_trigger_policy=POLICY,policy_contract_version='gesture-level-mode-policy-v2')
        return out

    def pause(self,reason='manual_pause',fail=False):
        tail = self.success_tail
        if tail and tail['active']:
            if reason in ('task_done','command_timeout') and not fail:
                return self._result(True, reason)
            tail['active'] = False
            tail['interrupted_reason'] = str(reason)
        self.release_event=None
        return super().pause(reason,fail)

    def apply_action(self,action,schema_version=VERSION,source='policy_rollout',**kwargs):
        try: a=np.asarray(action,dtype=float)
        except (TypeError,ValueError):return self._result(False,'invalid_action')
        if schema_version!=VERSION or a.shape!=(7,) or not np.isfinite(a).all():
            return self._result(False,'invalid_action_schema')
        if self.task_state in (TaskState.DONE,TaskState.FAIL):return self._result(False,'episode_ended_reset_required')
        self._pose_target(a[:3],a[3:6])
        self.left.set_gripper_width(float(np.clip(a[6],0,self.left.max_gripper_width_m)))
        self.paused=False;self.pause_reason=None;self._last_command_sim_time=float(self.data.time)
        self.start_task_timer()
        return self._result(True,requested=a)

    def action_vector_m(self):
        a=self.left
        return np.r_[a.command_position,matrix_to_rpy(a.command_rotation),a.gripper_command_width_m].astype(np.float32)

    action_vector=action_vector_m

    def action_contract(self):
        out=super().action_contract()
        out.update(version=VERSION,coordinate_frame="robot_base",gripper_trigger_policy=POLICY,policy_contract_version='gesture-level-mode-policy-v2',
            capabilities={'continuous_gripper':True,'fixed_closed_gripper':False,'free_orientation':False,'gripper_yaw':True})
        return out

    def step(self,dt=1/60):
        if not np.isfinite(dt) or dt<=0:raise ValueError('Expected positive physics interval')
        old=self.left.get_actual_pose()[0]
        n=int((dt+self._physics_remainder)/self.model.opt.timestep+1e-9)
        self._physics_remainder=max(0.,self._physics_remainder+dt-n*self.model.opt.timestep)
        for _ in range(n):
            if self.success_tail and self.success_tail['active'] and self.data.time >= self.success_tail['end_time'] - 1e-9:
                self.success_tail['active'] = False
                self.left.hold_gripper()
            if self.task_state != TaskState.DONE and self._last_command_sim_time is not None and self.data.time-self._last_command_sim_time>.25:
                self.pause('stale_control');self._last_command_sim_time=None
            self.left.advance_gripper()
            mujoco.mj_step(self.model,self.data)
        self.ee_speeds=[float(np.linalg.norm(self.left.get_actual_pose()[0]-old)/dt)]
        self._update_contacts()
        self.success_result=self.success_monitor.update(self)
        if self.task_state not in (TaskState.DONE,TaskState.FAIL):
            if self.success_result['success']:
                goal = max(self.left.gripper_command_width_m, self.left.gripper_goal_width_m)
                self.task_state = TaskState.DONE
                self.pause('task_done')
                now = float(self.data.time)
                seconds = float(self.config['recording'].get('post_success_seconds', 0.))
                self.success_tail = {'active': seconds > 0, 'success_time': now, 'end_time': now + seconds,
                                     'seconds': seconds, 'opening_goals_m': [goal],
                                     'source': 'accepted_opening_goal_at_done', 'interrupted_reason': None}
                if seconds > 0:
                    self.left.set_gripper_width(goal)
            elif not np.isfinite(self.data.qpos).all() or self.data.xpos[self.object_id,2]<.35:
                self.pause('object_fell_or_invalid_physics',fail=True)
            elif self.episode_timeout_enabled and self.task_elapsed_seconds>=self.config['evaluation']['max_episode_seconds']:
                self.pause('timeout',fail=True)
        return self.get_status()

    def get_status(self):
        a=self.left;p,r=a.get_actual_pose()
        v=self.data.qvel[self.object_dof_adr:self.object_dof_adr+6]
        return dict(task_id='pick_place_variation',task_mode='single_arm',arm_order=['left'],task_state=str(self.task_state),
            control_mode=str(self.control_mode),paused=self.paused,pause_reason=self.pause_reason,failure_reason=self.failure_reason,
            success=self.task_state==TaskState.DONE,success_tail=self.success_tail,placement_evidence=self.success_result,
            task_elapsed_seconds=self.task_elapsed_seconds,episode_timeout_enabled=self.episode_timeout_enabled,
            gripper_latch='OPEN' if a.gripper_command_width_m>=a.max_gripper_width_m/2 else 'CLOSED',release_ready=False,
            physical_contact=self.contact_control.status(),contacts=copy.deepcopy(self.contacts),grippers={'left':a.gripper_status()},
            actual_ee={'left':dict(position=p.tolist(),rotation=r.tolist())},
            commanded_ee={'left':dict(position=a.command_position.tolist(),rotation=a.command_rotation.tolist())},
            object_position=self.data.xpos[self.object_id].tolist(),object_rotation=self.data.xmat[self.object_id].reshape(3,3).tolist(),
            object_linear_velocity_mps=v[:3].tolist(),object_angular_velocity_radps=v[3:].tolist(),
            target_position=self.target_position.tolist(),target_yaw_rad=0.,ee_speeds_mps=self.ee_speeds,metrics=self.metrics.as_dict(),
            relative_pose_error_m=0.,relative_orientation_error_rad=0.,input_disagreement_m=0.,user_delta=self.user_delta,
            common_delta=[0.,0.,0.],simulation_time=float(self.data.time))
