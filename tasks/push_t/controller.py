"""Push-T physics, constrained orientation, contact evidence, and task completion."""
import copy
import math
import mujoco
import numpy as np
from simulation.mujoco.dual_arm.panda_arm_controller import matrix_to_rpy, rpy_to_matrix
from simulation.mujoco.dual_arm.task_metrics import DualArmMetrics
from simulation.mujoco.dual_arm.task_states import TaskState, ControlMode, GripperLatch
from simulation.mujoco.single_arm.base_controller import SingleArmController, SingleArmContact
from .scene import create_model, initial_state
from .success import PushTSuccess

SCHEMA="single-panda-push-v1"


class PushContact(SingleArmContact):
    def status(self):
        c=self.controller
        support = {
            'support_ready': c.support_force_n >= .1*.1*9.81,
            'support_surface': 'table',
            'support_height_gap_m': float(c.data.xpos[c.object_id,2]-.015-.4),
        }
        if not c.fixed_closed_gripper:
            return {**super().status(), **support}
        mode=c.interaction_mode
        output={'state':'FREE','control_protocol':self.protocol,'gripper_trigger_policy':'push_locked_v1',
            'policy_contract_version':'single-push-rate-v1','ever_dual':False,'released':False,
            **support,'support_force_n':c.support_force_n,
            'contact_forces_n':{'left':list(c.finger_forces)},'grasp_stable':{'left':False},'stable_grasps':{'left':False},
            'interaction_modes':{'left':mode},'interaction_mode_event_id':{'left':c.mode_event_id},
            'fixed_gripper':True,'fixed_gripper_reason':'push_task_closed_gripper',
            'gripper_execution':{'left':{'pending':False,'state':'LOCKED','reason':'push_task_closed_gripper'}},
            'gripper_authorization':{'left':{'active':False}},'gripper_baseline':{'left':None}}
        for key in ('release_intent','release_executed','release_opening','release_armed','release_reentry_pending',
                    'rate_interrupted_release_hold','aperture_direct_enabled','gripper_rate_enabled'):
            output[key]={'left':False}
        for key in ('release_intent_event_id','release_event_id'):
            output[key]={'left':None}
        output['hold_width_m']={'left':0.};output['operation_hold_width_m']={'left':0.}
        output['gripper_goal_width_m']={'left':0.};output['gripper_command_width_m']={'left':0.}
        output['release_cycle_state']={'left':'IDLE'};output['release_progress_s']={'left':0.}
        output['gripper_rate_direction']={'left':0.};output['release_reason']={'left':'push_task_closed_gripper'}
        return output


class PushController(SingleArmController):
    model_factory=staticmethod(create_model)
    contact_type=PushContact
    schema_version=SCHEMA
    supported_gripper_policies=('push_locked_v1','palm_fist_level_v2')

    def reset(self,seed=0):
        self.seed=int(seed);mujoco.mj_resetData(self.model,self.data)
        sampled=initial_state(self.config,self.seed)
        self.data.qpos[self.object_qpos_adr:self.object_qpos_adr+7]=np.r_[sampled['object_position'],sampled['object_quaternion_wxyz']]
        self.model.body_pos[self.target_id]=sampled['target_position']
        target_yaw=sampled['target_yaw_rad']
        self.model.body_quat[self.target_id]=[math.cos(target_yaw/2),0,0,math.sin(target_yaw/2)]
        self.target_position=np.asarray(sampled['target_position']);self.target_yaw=sampled['target_yaw_rad']
        self.left.reset();self.data.qvel[:]=0.;mujoco.mj_forward(self.model,self.data)
        self.task_state=TaskState.PREGRASP;self.control_mode=ControlMode.IDLE
        self.gripper_latch=GripperLatch.CLOSED;self.paused=False;self.pause_reason=None;self.failure_reason=None
        self.release_event=None;self.support_surface='table'
        self.interaction_mode='HOLD';self.mode_event_id=None;self.hand_state={};self.telemetry={}
        self.metrics=DualArmMetrics();self.success_monitor=PushTSuccess(self.config)
        self.success_tail=None;self.success_result={};self.last_action_result=None
        self.gripper_event=False;self.last_gripper_event=None;self._seen_event_ids=set()
        self._task_started_at=None;self._physics_remainder=0.;self._last_command_sim_time=None
        self._last_sent_at=-math.inf;self.user_delta={'left':[0.,0.,0.]};self.common_delta=[0.,0.,0.]
        self.input_disagreement_m=0.;self.relative_pose_error_m=0.;self.relative_orientation_error_rad=0.
        self.finger_forces=[0.,0.];self.support_force_n=0.;self.contacts={}
        self.ee_speeds=[0.];self._previous_ee_positions=[self.left.get_actual_pose()[0]]
        self.initial_state={**sampled,'config_hash':self.config_hash,'arm_order':['left'],
            'base_transforms':{'left':{'position':[0.,0.,0.],'quaternion_wxyz':[1.,0.,0.,0.]}},
            'task_frame':{'position':[0.,0.,0.],'quaternion_wxyz':[1.,0.,0.,0.]}}
        self._update_contacts();return self.get_status()

    def _submit_delta(self,delta):
        """Report an explicit IK veto as a rejection, never as accepted motion."""
        position=self.left.command_position.copy();rotation=self.left.command_rotation.copy();ctrl=self.data.ctrl.copy()
        result=self.left.move_delta_task_frame(*delta)
        rejected=result is False or (isinstance(result,dict) and result.get('accepted') is False)
        if rejected:
            self.left.command_position=position;self.left.command_rotation=rotation;self.data.ctrl[:]=ctrl
            return False
        return True

    def apply_action(self,action,schema_version=SCHEMA,source='scripted_test',**kwargs):
        try:a=np.asarray(action,dtype=float)
        except (TypeError,ValueError):return self._result(False,'invalid_action')
        if schema_version!=SCHEMA or a.shape!=(7,) or not np.isfinite(a).all():return self._result(False,'invalid_action_schema')
        if self.fixed_closed_gripper and abs(a[6])>1e-9:return self._result(False,'push_gripper_must_remain_closed',a)
        if self.task_state in (TaskState.DONE,TaskState.FAIL):return self._result(False,'episode_ended_reset_required',a)
        # Full RPY is explicit in A7, but this pushing protocol fixes source orientation.
        wanted=rpy_to_matrix(a[3:6]);angle=np.arccos(np.clip((np.trace(self.left.fixed_rotation.T@wanted)-1)/2,-1,1))
        if angle>.01:return self._result(False,'push_orientation_locked',a)
        delta=a[:3]-self.left.world_to_task(self.left.command_position)
        cap=self.config['control']['max_ee_step_m'];length=np.linalg.norm(delta)
        if length>cap:delta*=cap/length
        if not self._submit_delta(delta):return self._result(False,'ik_target_rejected',a)
        if not self.fixed_closed_gripper:
            self.left.set_gripper_width(float(np.clip(a[6],0.,self.left.max_gripper_width_m)))
        self.paused=False;self.pause_reason=None;self.control_mode=ControlMode.XY
        self.interaction_mode='XY_HOLD';self.mode_event_id=None;self._last_command_sim_time=float(self.data.time)
        self.start_task_timer()
        return self._result(True,None,a)

    def step(self,dt=1/60):
        if not np.isfinite(dt) or dt<=0:raise ValueError('positive finite step required')
        budget=dt+self._physics_remainder;n=int(budget/self.model.opt.timestep+1e-9)
        self._physics_remainder=max(0.,budget-n*self.model.opt.timestep)
        holding_input=self.interaction_mode=='HOLD' and self.mode_event_id is not None
        if not self.paused and not holding_input and self.task_state not in (TaskState.DONE,TaskState.FAIL):
            self.left.track_target()
        previous=self.left.get_actual_pose()[0]
        for _ in range(n):
            if self.fixed_closed_gripper:
                self.left.gripper_goal_width_m=0.
                self.left._write_gripper_width(0.)
            else:
                if self._last_command_sim_time is not None and self.data.time-self._last_command_sim_time>.25:
                    self.pause('stale_control')
                self.left.advance_gripper()
            self.data.ctrl[self.left.yaw_actuator_id]=0.
            mujoco.mj_step(self.model,self.data)
        self._update_contacts()
        self.ee_speeds=[float(np.linalg.norm(self.left.get_actual_pose()[0]-previous)/dt)]
        self.success_result=self.success_monitor.update(self)
        if self.task_state not in (TaskState.DONE,TaskState.FAIL) and self.success_result['success']:
            self.task_state=TaskState.DONE;self.pause('task_done')
            self.success_tail={'active':False,'success_time':float(self.data.time),'end_time':float(self.data.time),'seconds':0.}
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():self.pause('nonfinite_physics',fail=True)
        elif self.data.xpos[self.object_id,2]<.35:self.pause('object_fell',fail=True)
        elif (self.episode_timeout_enabled and self._task_started_at is not None
              and self.task_elapsed_seconds>=self.config['evaluation']['max_episode_seconds']
              and self.task_state not in (TaskState.DONE,TaskState.FAIL)):self.pause('timeout',fail=True)
        return self.get_status()

    def action_vector_m(self):
        return np.r_[self.left.world_to_task(self.left.command_position),
            matrix_to_rpy(self.left.task_rotation.T@self.left.command_rotation),self.left.gripper_command_width_m].astype(np.float32)

    action_vector=action_vector_m

    def get_status(self):
        pose,rotation=self.left.get_actual_pose();obj=self.data.xpos[self.object_id];rot=self.data.xmat[self.object_id].reshape(3,3)
        velocity=self.data.qvel[self.object_dof_adr:self.object_dof_adr+6]
        return {'task_id':'push_t','arm_order':['left'],'task_mode':'single_arm','task_state':str(self.task_state),
            'control_mode':str(self.control_mode),'paused':self.paused,'pause_reason':self.pause_reason,
            'failure_reason':self.failure_reason,'success':self.task_state==TaskState.DONE,
            'success_tail':copy.deepcopy(self.success_tail),'push_t_coverage':self.success_monitor.coverage,
            'push_success_evidence':dict(self.success_result),'task_elapsed_seconds':self.task_elapsed_seconds,
            'episode_timeout_enabled':self.episode_timeout_enabled,'gripper_latch':'OPEN' if self.left.gripper_command_width_m>=self.left.max_gripper_width_m/2 else 'CLOSED','release_ready':False,
            'physical_contact':self.contact_control.status(),'contacts':copy.deepcopy(self.contacts),
            'grippers':{'left':self.left.gripper_status()},'actual_ee':{'left':{'position':pose.tolist(),'rotation':rotation.tolist()}},
            'commanded_ee':{'left':{'position':self.left.command_position.tolist(),'rotation':self.left.command_rotation.tolist()}},
            'object_position':obj.tolist(),'object_rotation':rot.tolist(),'object_linear_velocity_mps':velocity[:3].tolist(),
            'object_angular_velocity_radps':velocity[3:].tolist(),'target_position':self.target_position.tolist(),
            'target_yaw_rad':self.target_yaw,'ee_speeds_mps':list(self.ee_speeds),'metrics':self.metrics.as_dict(),
            'relative_pose_error_m':0.,'relative_orientation_error_rad':0.,'input_disagreement_m':0.,
            'user_delta':self.user_delta,'common_delta':[0.,0.,0.],'simulation_time':float(self.data.time)}

