"""Bounded single-arm Cartesian executor, adapted from the source task.
Only actuator targets change during execution. RPY uses the recorded hand frame;
its dedicated yaw joint is distinct from the 7 Panda arm joints.
"""
import math
import numpy as np
import mujoco

DEFAULT_MAX_XYZ_STEP_M = 0.01
DEFAULT_MAX_JOINT_STEP_RAD = 0.03
DEFAULT_MAX_YAW_STEP_RAD = 0.02

def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])

def apply_cartesian_action(env, action: np.ndarray, *, max_xyz_step_m: float = DEFAULT_MAX_XYZ_STEP_M,
                           max_joint_step_rad: float = DEFAULT_MAX_JOINT_STEP_RAD,
                           max_yaw_step_rad: float = DEFAULT_MAX_YAW_STEP_RAD) -> None:
    """Track the predicted pose with the recorder's orientation-first, rate-limited control."""
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("ACT returned a non-finite or non-7D action")
    model, data, ik = env.model, env.data, env.action_data
    previous_arm_target = data.ctrl[:7].copy()
    previous_yaw_target = float(data.ctrl[env.gripper_yaw_actuator_id])
    ik.qpos[:] = data.qpos
    ik.qpos[:7] = previous_arm_target
    ik.qpos[env.gripper_yaw_qpos_address] = previous_yaw_target
    ik.qvel[:] = 0
    mujoco.mj_forward(model, ik)
    base_rotation = ik.xmat[env.base_id].reshape(3, 3)
    target_position = ik.xpos[env.base_id] + base_rotation @ action[:3]
    position_step = target_position - ik.xpos[env.hand_id]
    position_step *= min(1.0, max_xyz_step_m / max(np.linalg.norm(position_step), 1e-12))

    # Demonstrations use the dedicated yaw joint for Pointing_Up, with the arm
    # holding its initial orientation. Recover that joint target from the hand
    # pose; the rotation matrix makes +pi and -pi roll labels equivalent.
    target_rotation_in_base = rpy_matrix(action[3:6])
    relative_rotation = env.initial_hand_rotation_in_base.T @ target_rotation_in_base
    target_yaw = math.atan2(relative_rotation[0, 1], relative_rotation[0, 0])
    yaw_delta = (target_yaw - previous_yaw_target + math.pi) % (2 * math.pi) - math.pi
    yaw_delta = float(np.clip(yaw_delta, -max_yaw_step_rad, max_yaw_step_rad))
    yaw_joint_limits = model.jnt_range[env.gripper_yaw_joint_id]
    yaw_target = float(np.clip(previous_yaw_target + yaw_delta, *yaw_joint_limits))
    yaw_target = float(np.clip(yaw_target,
                               data.qpos[env.gripper_yaw_qpos_address] - env.args.max_joint_target_lead,
                               data.qpos[env.gripper_yaw_qpos_address] + env.args.max_joint_target_lead))
    yaw_target = float(np.clip(yaw_target, previous_yaw_target - max_yaw_step_rad,
                               previous_yaw_target + max_yaw_step_rad))
    ik.qpos[env.gripper_yaw_qpos_address] = yaw_target
    mujoco.mj_forward(model, ik)

    c, s = math.cos(yaw_target), math.sin(yaw_target)
    local_yaw_rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    desired_rotation = base_rotation @ env.initial_hand_rotation_in_base @ local_yaw_rotation
    current_rotation = ik.xmat[env.hand_id].reshape(3, 3)
    rotation_error = 0.5 * sum(
        np.cross(current_rotation[:, axis], desired_rotation[:, axis]) for axis in range(3)
    )
    mujoco.mj_jacBody(model, ik, env.jacp, env.jacr, env.hand_id)
    rotation_jacobian = env.jacr[:, :7]
    position_jacobian = env.jacp[:, :7]
    rotation_inverse = rotation_jacobian.T @ np.linalg.solve(
        rotation_jacobian @ rotation_jacobian.T + 0.006**2 * np.eye(3), np.eye(3)
    )
    orientation_step = rotation_inverse @ rotation_error
    rotation_nullspace = np.eye(7) - rotation_inverse @ rotation_jacobian
    projected_position_jacobian = position_jacobian @ rotation_nullspace
    remaining_position = position_step - position_jacobian @ orientation_step
    arm_step = orientation_step + rotation_nullspace @ projected_position_jacobian.T @ np.linalg.solve(
        projected_position_jacobian @ projected_position_jacobian.T + 0.03**2 * np.eye(3),
        remaining_position,
    )
    arm_step = np.clip(arm_step, -max_joint_step_rad, max_joint_step_rad)
    arm_target = previous_arm_target + arm_step
    lead = arm_target - data.qpos[:7]
    lead *= min(1.0, env.args.max_joint_target_lead / max(np.max(np.abs(lead)), 1e-12))
    arm_target = data.qpos[:7] + lead
    arm_target = np.clip(arm_target, previous_arm_target - max_joint_step_rad,
                         previous_arm_target + max_joint_step_rad)
    control_limits = model.actuator_ctrlrange[:7]
    data.ctrl[:7] = np.clip(arm_target, control_limits[:, 0], control_limits[:, 1])
    data.ctrl[env.gripper_yaw_actuator_id] = yaw_target
