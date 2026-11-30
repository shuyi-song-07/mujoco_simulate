"""One-arm input, gripper rate, telemetry, and recording contracts."""
from __future__ import annotations
import copy
import math
import time
import numpy as np
import mujoco
from simulation.mujoco.dual_arm.panda_arm_controller import PandaArmController
from simulation.mujoco.dual_arm.task_states import TaskState, ControlMode
from simulation.mujoco.dual_arm.config import config_hash
STATE_NAMES=[f'left_joint{i}' for i in range(1,8)]+['left_gripper_yaw_rad','left_finger_width']
ACTION_NAMES=[f'left_{name}' for name in ('x','y','z','roll','pitch','yaw','gripper_width_m')]


class SinglePandaArm(PandaArmController):
    def __init__(self, model, data, config):
        super().__init__(model,data,'left',config)
        self.yaw_joint_id=model.joint('left_gripper_yaw_joint').id
        self.yaw_qpos_index=int(model.jnt_qposadr[self.yaw_joint_id])
        self.yaw_dof_index=int(model.jnt_dofadr[self.yaw_joint_id])
        self.yaw_actuator_id=model.actuator('left_gripper_yaw_actuator').id

    def reset(self, home_qpos=None, gripper='closed'):
        # Use the source joint home exactly, rather than solving a different pose.
        q=np.asarray(self.config['scene']['home_qpos'] if home_qpos is None else home_qpos,dtype=float)
        self.data.qpos[self.qpos_indices]=q;self.data.ctrl[self.actuator_ids]=q
        self.data.qpos[self.yaw_qpos_index]=0.;self.data.ctrl[self.yaw_actuator_id]=0.
        width=self.max_gripper_width_m if gripper=='open' else 0.
        self.data.qpos[self.finger_qpos_indices]=width/2
        self.gripper_requested_width_m=self.gripper_goal_width_m=width
        self._write_gripper_width(width)
        mujoco.mj_forward(self.model,self.data)
        self.command_position,self.command_rotation=self.get_actual_pose()
        self.fixed_rotation=self.command_rotation.copy()
        self._ik_tick_time=None;self._ik_tick_origin=None;self._gripper_tick=None
        self.workspace_clamped=False;self.workspace_violation_count=0

    def state_vector(self):
        return np.r_[self.data.qpos[self.qpos_indices],self.data.qpos[self.yaw_qpos_index],
                     np.sum(self.data.qpos[self.finger_qpos_indices])].astype(np.float32)

    def freeze(self):
        # Retain issued targets. A pause must not invent a Cartesian or yaw jump.
        self.hold_gripper()


class SingleArmContact:
    """Recorder hooks shared by the single-arm controllers."""
    rate_control=True
    edge_control=False
    protocol='gesture-rate-gripper-v3'

    def __init__(self,controller):
        self.controller=controller
        self.limits=controller.config.get('contact_control',{})
        self.release_clock='simulation';self.clock=lambda:float(controller.data.time)

    def set_input_clock(self,clock,name):
        self.clock=clock;self.release_clock=name

    def cancel_release(self,reason):
        # The shared input mailbox also uses this simulation-thread hook when
        # an admitted pause is superseded or an input lease is rejected. There
        # is no release lease, but the motion interruption must still survive.
        return self.controller.pause(reason)

    def has_grasp(self):
        return False

    def status(self):
        c=self.controller
        w=c.left.gripper_status()
        active=not c.paused
        opening=active and c.interaction_mode=='Z_OPEN'
        grasp=self.has_grasp()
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
            gripper_trigger_policy=c.gripper_policy,policy_contract_version='gesture-level-mode-policy-v2',
            ever_dual=False,released=c.release_event is not None,
            support_surface=c.support_surface,support_ready=c.support_force_n>.01,support_force_n=c.support_force_n,
            contact_forces_n={'left':list(c.finger_forces)},**{k:{'left':v} for k,v in values.items()})

class SingleArmController:
    arm_order=('left',)

    def __init__(self,config,model=None,data=None):
        self.config=copy.deepcopy(config);self.config_hash=config_hash(self.config)
        self.model=self.model_factory(self.config) if model is None else model
        self.data=mujoco.MjData(self.model) if data is None else data
        self.left=SinglePandaArm(self.model,self.data,self.config);self.arms=(self.left,)
        self.continuous_gripper=True;self.continuous_task=True;self.rigid_control=None
        self.object_id=self.model.body('cooperative_object').id
        self.object_geom_id=self.model.geom('object_geom').id
        self.object_geoms=set(np.flatnonzero(self.model.geom_bodyid==self.object_id))
        self.target_id=self.model.body('target').id
        self.object_joint_id=self.model.joint('object_freejoint').id
        self.object_qpos_adr=int(self.model.jnt_qposadr[self.object_joint_id])
        self.object_dof_adr=int(self.model.jnt_dofadr[self.object_joint_id])
        self.finger_geoms={'left':[set(np.flatnonzero(self.model.geom_bodyid==self.model.body(name).id))
            for name in ('left_left_finger','left_right_finger')]}
        self.robot_geoms={'left':set(i for i,b in enumerate(self.model.geom_bodyid)
            if self.model.body_rootid[b]==self.model.body('left_link0').id)}
        self.episode_timeout_enabled=True
        self.gripper_policy=self.config['gesture_control']['gripper_trigger_policy']
        if self.gripper_policy not in self.supported_gripper_policies:
            raise ValueError(f'Unsupported single-arm gripper policy: {self.gripper_policy}')
        self.fixed_closed_gripper=self.gripper_policy=='push_locked_v1'
        self.policy_version='single-push-rate-v1' if self.fixed_closed_gripper else 'gesture-level-mode-policy-v2'
        self.contact_control=self.contact_type(self)
        self.reset(0)

    @property
    def gripper_width_limits(self): return [self.left.max_gripper_width_m]

    @property
    def release_ready(self): return False

    @property
    def task_elapsed_seconds(self):
        return 0. if self._task_started_at is None else float(self.data.time)-self._task_started_at

    def set_episode_timeout_enabled(self,enabled): self.episode_timeout_enabled=bool(enabled)

    def start_task_timer(self):
        if self._task_started_at is None:self._task_started_at=float(self.data.time)
        return self._task_started_at

    def pause(self,reason='manual_pause',fail=False):
        if not self.paused:self.metrics.pause_count+=1
        self._last_command_sim_time=None
        self.paused=True;self.pause_reason=str(reason);self.control_mode=ControlMode.PAUSE
        self.interaction_mode='HOLD';self.mode_event_id=None;self.user_delta={'left':[0.,0.,0.]};self.left.freeze()
        if fail:self.task_state=TaskState.FAIL;self.failure_reason=str(reason)
        return self._result(True,reason)

    def begin_recording(self):
        """Keep the pose, but never attribute recording frames to practice input.

        The common service invokes this before the first recording snapshot.
        Event history remains intact: reusing a practice event is still invalid.
        A fresh guarded camera sample is required before target tracking resumes.
        """
        return self.pause('record_start_baseline')

    def resume(self):
        if self.task_state in (TaskState.DONE,TaskState.FAIL):return self._result(False,'episode_ended_reset_required')
        self.paused=False;self.pause_reason=None;self.control_mode=ControlMode.IDLE
        return self._result(True)

    def update_telemetry(self,telemetry):
        if not isinstance(telemetry,dict):return False
        self.telemetry=copy.deepcopy(telemetry)
        if isinstance(telemetry.get('hands'),dict):self.hand_state=copy.deepcopy(telemetry['hands'])
        if self.task_state in (TaskState.DONE,TaskState.FAIL):return True
        reason=self._telemetry_pause_reason(telemetry)
        if reason:self.pause(reason)
        # Telemetry is observational. It cannot itself resume an old target.
        return reason!='invalid_telemetry_mode'

    @staticmethod
    def _telemetry_pause_reason(telemetry):
        try:mode=ControlMode(str(telemetry.get('control_mode','IDLE')).upper())
        except ValueError:return 'invalid_telemetry_mode'
        hands=telemetry.get('hands')
        if hands is not None and (not isinstance(hands,dict) or not isinstance(hands.get('left'),dict)):
            return 'invalid_tracking_metadata'
        lost=isinstance(hands,dict) and hands.get('left',{}).get('visible') is not True
        if lost:return 'hand_lost'
        if telemetry.get('calibrated') is False:return 'calibration_required'
        if mode==ControlMode.PAUSE:return telemetry.get('pause_reason') or 'operator_pause'
        return None

    def _result(self,accepted,reason=None,requested=None,modes=None):
        if not accepted:self.metrics.rejected_command_count+=1
        modes=modes or [self.interaction_mode]
        result={'accepted':bool(accepted),'reason':reason,'arm_order':['left'],
            'control_protocol':'gesture-rate-gripper-v3','gripper_trigger_policy':self.gripper_policy,
            'policy_contract_version':self.policy_version,'interaction_modes':list(modes),
            'release_intent':[m=='Z_OPEN' for m in modes],
            'requested_target':self.action_vector_m().tolist() if requested is None else np.asarray(requested).tolist(),
            'projected_target':self.action_vector_m().tolist(),'accepted_target':self.action_vector_m().tolist(),
            'physical_contact':self.contact_control.status(),'task_state':str(self.task_state)}
        self.last_action_result=result;return result

    def apply_command(self,payload,now_ms=None):
        if not isinstance(payload,dict):return self._result(False,'invalid_payload')
        command=payload.get('command')
        if command=='pause':return self.pause(payload.get('reason','manual_pause'))
        if command=='resume':return self.resume()
        if command=='metric_action':return self.apply_action(payload.get('action'),schema_version=payload.get('schema_version',self.schema_version),source='policy')
        if command!='continuous_input':return self._result(False,'unsupported_single_push_command')
        if self.task_state in (TaskState.DONE,TaskState.FAIL):return self._result(False,'episode_ended_reset_required')
        # HTTP has a raw-hand guard as well. Keep ordering/age enforcement here
        # for direct callers and prevent rejected packets from advancing clocks.
        clock=time.time()*1000 if now_ms is None else now_ms
        sent_at=payload.get('sentAt',clock)
        if type(clock) not in (int,float) or type(sent_at) not in (int,float) or not math.isfinite(clock) or not math.isfinite(sent_at):
            return self._result(False,'invalid_timestamp')
        age=clock-sent_at
        if age>self.config['control']['max_command_age_ms'] or age<0:
            self.metrics.stale_command_count+=1;return self._result(False,'stale_command')
        if sent_at<self._last_sent_at:
            self.metrics.stale_command_count+=1;return self._result(False,'out_of_order_command')
        modes=payload.get('interaction_modes');deltas=payload.get('delta_task_m')
        if not isinstance(modes,(tuple,list)) or len(modes)!=1 or type(modes[0]) is not str or modes[0] not in {'XY_HOLD','Z_OPEN','Z_CLOSE','HOLD'}:
            return self._result(False,'invalid_interaction_modes')
        try:delta=np.asarray(deltas['left'],dtype=float)
        except (KeyError,TypeError,ValueError):return self._result(False,'invalid_continuous_input')
        if delta.shape!=(3,) or not np.isfinite(delta).all():return self._result(False,'invalid_continuous_input')
        mode=modes[0]
        plane=payload.get('mode')
        if plane not in ('XY','Z') or (mode=='XY_HOLD' and plane!='XY') or (mode in ('Z_OPEN','Z_CLOSE') and plane!='Z'):
            return self._result(False,'interaction_plane_mismatch')
        if payload.get('control_protocol')!='gesture-rate-gripper-v3':return self._result(False,'gesture_control_protocol_required')
        intent=payload.get('release_intent')
        if not isinstance(intent,(list,tuple)) or len(intent)!=1 or type(intent[0]) is not bool or intent[0]!=(mode=='Z_OPEN'):
            return self._result(False,'release_intent_mode_mismatch')
        telemetry=payload.get('telemetry')
        if telemetry is not None:
            if not isinstance(telemetry,dict):return self._result(False,'invalid_tracking_metadata')
            reason=self._telemetry_pause_reason(telemetry)
            if reason:self.pause(reason);return self._result(False,reason)
        if ((mode=='XY_HOLD' and abs(delta[2])>1e-12) or (mode in {'Z_OPEN','Z_CLOSE'} and np.any(np.abs(delta[:2])>1e-12))
                or (mode=='HOLD' and np.any(np.abs(delta)>1e-12))):return self._result(False,'interaction_motion_forbidden')
        event=payload.get('eventId')
        if type(event) is not str or not 1<=len(event)<=256:return self._result(False,'event_id_required')
        if event in self._seen_event_ids:return self._result(False,'duplicate_event')
        if len(self._seen_event_ids)>=65536:return self._result(False,'event_history_full_reset_scene')
        length=np.linalg.norm(delta);cap=self.config['control']['max_ee_step_m']
        if length>cap:delta*=cap/length
        requested=self.action_vector_m().copy();requested[:3]+=delta
        if length>1e-12:
            if not self._submit_delta(delta):return self._result(False,'ik_target_rejected',requested,modes)
            self.start_task_timer()
        self._seen_event_ids.add(event);self._last_sent_at=sent_at
        # Both single-arm tasks accept trusted HOLD as zero motion. Each task
        # applies its own gripper policy to the accepted mode.
        self.paused=False
        self.pause_reason=None
        self.interaction_mode=mode;self.mode_event_id=event
        self.control_mode=ControlMode.XY if mode=='XY_HOLD' else ControlMode.Z if mode in ('Z_OPEN','Z_CLOSE') else ControlMode.IDLE
        self.user_delta={'left':delta.tolist()};self._last_command_sim_time=float(self.data.time)
        self.apply_gripper_mode(mode)
        return self._result(True,'push_gripper_locked' if self.fixed_closed_gripper else None,requested,modes)

    def apply_gripper_mode(self,mode):
        if self.fixed_closed_gripper:
            return
        if mode=='Z_OPEN':
            self.left.set_gripper_width(self.left.max_gripper_width_m)
        elif mode=='Z_CLOSE':
            self.left.set_gripper_width(0.)
        else:
            self.left.hold_gripper()

    def _update_contacts(self):
        forces=[0.,0.];self.support_force_n=0.;robot_contact=False;force=np.zeros(6)
        table=self.model.geom('table_geom').id
        for i in range(self.data.ncon):
            con=self.data.contact[i];g1,g2=int(con.geom1),int(con.geom2)
            if not ({g1,g2}&self.object_geoms):continue
            other=g2 if g1 in self.object_geoms else g1
            mujoco.mj_contactForce(self.model,self.data,i,force);normal=max(0.,float(force[0]))
            if other==table:self.support_force_n+=normal
            if other in self.robot_geoms['left']:robot_contact=True
            for j,ids in enumerate(self.finger_geoms['left']):
                if other in ids:forces[j]+=normal
        self.finger_forces=forces;flags=[f>=.05 for f in forces]
        self.contacts={'left':all(flags),'left_fingers':flags,'finger_normal_force_n':{'left':forces},
            'left_grip_forces_n':forces,'robot_object':robot_contact,'support_force_n':self.support_force_n}

    def consume_gripper_event(self):
        self.gripper_event=False;return None

    def state_vector(self):return self.left.state_vector()

    def action_contract(self):
        return {'version':self.schema_version,'arm_order':['left'],'state_names':STATE_NAMES,'action_names':ACTION_NAMES,
            'state_units':['rad']*8+['m'],'action_units':['m']*3+['rad']*3+['m'],
            'coordinate_frame':'task_frame','rotation_convention':'Rz(yaw) @ Ry(pitch) @ Rx(roll)',
            'gripper_max_width_m':[self.left.max_gripper_width_m],
            'capabilities':{'continuous_gripper':not self.fixed_closed_gripper,'fixed_closed_gripper':self.fixed_closed_gripper,'free_orientation':False},
            'control_protocol':'gesture-rate-gripper-v3','gripper_trigger_policy':self.gripper_policy,
            'policy_contract_version':self.policy_version}

    def snapshot(self):
        return {'time':float(self.data.time),'qpos':self.data.qpos.copy(),'qvel':self.data.qvel.copy(),'ctrl':self.data.ctrl.copy(),
            'body_pos':self.model.body_pos.copy(),'body_quat':self.model.body_quat.copy(),
            'state':self.state_vector(),'action':self.action_vector_m(),'status':self.get_status(),
            'initial_state':copy.deepcopy(self.initial_state)}
