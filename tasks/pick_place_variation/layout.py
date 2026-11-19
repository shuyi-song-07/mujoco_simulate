"""Dataset-era random layout and feasibility helpers (d6a3dde).
Extracted without runtime support corrections or forced gripper/arm locking.
"""
import numpy as np
import mujoco
INITIAL_ARM_QPOS = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8])
DISTRACTOR_NAMES = ("distractor_blue", "distractor_green", "distractor_yellow")
GRIPPER_HAND_ABOVE_CUBE_TOP = 0.075
GRIPPER_PAD_CENTER_ABOVE_CUBE_CENTER = 0.1034
LAYOUT_APPROACH_CLEARANCE = 0.050
GRASP_HEIGHT_MARGIN = 0.001

class LayoutSampler:
    def randomize_object_positions(self, attempt: int = 0) -> None:
        """Sample separated, reachable tabletop objects and an empty goal."""
        cube_low = np.array([self.args.cube_x_min, self.args.cube_y_min])
        cube_high = np.array([self.args.cube_x_max, self.args.cube_y_max])
        target_low = np.array([self.args.plate_x_min, self.args.plate_y_min])
        target_high = np.array([self.args.plate_x_max, self.args.plate_y_max])
        if self.args.task_mode == "pick_place":
            red_half = float(self.rng.uniform(0.025, 0.034))
            cube_yaw = float(self.rng.uniform(-np.pi, np.pi))
            self._set_box_half_size(self.cube_id, self.cube_geom_id, red_half)
            distractor_halves = {}
            for name, body_id in zip(DISTRACTOR_NAMES, self.distractor_ids):
                half = float(self.rng.uniform(0.018, 0.039))
                self._set_box_half_size(body_id, int(self.model.body_geomadr[body_id]), half)
                distractor_halves[name] = half
            red_z = self.args.table_top_z + red_half + 0.002
            red_grasp_hand_z = max(
                self.args.table_top_z + red_half + GRIPPER_PAD_CENTER_ABOVE_CUBE_CENTER,
                self.args.table_top_z + 2 * red_half + GRIPPER_HAND_ABOVE_CUBE_TOP,
            ) + GRASP_HEIGHT_MARGIN
            for _ in range(2_000):
                cube_xy = self.rng.uniform(cube_low, cube_high)
                target_xy = self.rng.uniform(target_low, target_high)
                if self.args.task_mode == "pick_place" and getattr(self.args, "layout_sides", "any") == "split":
                    azimuth = np.deg2rad(self.args.observation_azimuth)
                    right = np.array([np.sin(azimuth), -np.cos(azimuth)])
                    lookat_xy = np.array([self.args.observation_lookat_x,
                                          self.args.observation_lookat_y])
                    # Signed horizontal offset in the fixed overview camera.
                    # Keep both objects away from the centre line while x/y
                    # still vary within their reachable random ranges.
                    if (np.dot(cube_xy - lookat_xy, right) >= -0.05
                            or np.dot(target_xy - lookat_xy, right) <= 0.05):
                        continue
                if not (
                    self._safe_xy(cube_xy, red_half)
                    and self._safe_xy(target_xy, 0.09)
                ):
                    continue
                cluster_radius = red_half * np.sqrt(2)
                minimum_target_distance = max(
                    self.args.object_min_separation,
                    cluster_radius + 0.09 + 0.025,
                )
                if np.linalg.norm(cube_xy - target_xy) < minimum_target_distance:
                    continue
                if not (
                    self._pose_reachable(cube_xy, red_grasp_hand_z)
                    and (red_grasp_hand_z is None or self._pose_reachable(
                        cube_xy, red_grasp_hand_z + LAYOUT_APPROACH_CLEARANCE
                    ))
                    and (red_grasp_hand_z is None or self._stack_approach_stable(
                        cube_xy, red_grasp_hand_z + 0.08
                    ))
                    and self._pose_reachable(target_xy)
                ):
                    continue
                placements = [(cube_xy, cluster_radius), (target_xy, 0.09)]
                distractor_poses = {}
                for name in DISTRACTOR_NAMES:
                    half = distractor_halves[name]
                    for _ in range(250):
                        xy = self.rng.uniform(cube_low, cube_high)
                        radius = half * np.sqrt(2)
                        if self._safe_xy(xy, half) and all(np.linalg.norm(xy - other) > radius + other_radius + 0.025 for other, other_radius in placements):
                            placements.append((xy, radius))
                            distractor_poses[name] = (xy, half, float(self.rng.uniform(-np.pi, np.pi)))
                            break
                    else:
                        break
                if len(distractor_poses) == len(self.distractor_ids):
                    break
            else:
                raise RuntimeError("Safe workspace cannot fit the randomized objects and target.")
            self.current_layout = [{
                "name": "cube", "xy_m": cube_xy.tolist(),
                "z_m": red_z, "half_size_m": red_half, "yaw_rad": cube_yaw,
                "stacked_on": None,
            }]
            for name in DISTRACTOR_NAMES:
                xy, half, yaw = distractor_poses[name]
                body_id = self._body_id(name)
                address = int(self.model.jnt_qposadr[self.model.body_jntadr[body_id]])
                z = self.args.table_top_z + half + 0.002
                self.data.qpos[address:address + 3] = [xy[0], xy[1], z]
                self.data.qpos[address + 3:address + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                self.current_layout.append({
                    "name": name, "xy_m": xy.tolist(), "z_m": z,
                    "half_size_m": half, "yaw_rad": yaw, "stacked_on": None,
                })
        else:
            for _ in range(1_000):
                cube_xy = self.rng.uniform(cube_low, cube_high)
                target_xy = self.rng.uniform(target_low, target_high)
                if np.linalg.norm(cube_xy - target_xy) >= self.args.object_min_separation:
                    break
            else:
                raise RuntimeError("Object randomization ranges cannot satisfy --object-min-separation.")
            cube_yaw = float(np.deg2rad(self.rng.uniform(self.args.cube_yaw_min_deg, self.args.cube_yaw_max_deg)))
            self.current_layout = []

        # The cube has a free joint, so its pose lives in qpos. The plate is a
        # fixed MuJoCo body, so its position lives in model.body_pos.
        self.data.qpos[self.cube_qpos_address : self.cube_qpos_address + 3] = [
            cube_xy[0],
            cube_xy[1],
            red_z if self.args.task_mode == "pick_place" else self.args.table_top_z + self.args.cube_half_size + 0.002,
        ]
        self.data.qpos[self.cube_qpos_address + 3 : self.cube_qpos_address + 7] = [
            np.cos(cube_yaw / 2.0),
            0.0,
            0.0,
            np.sin(cube_yaw / 2.0),
        ]
        self.model.body_pos[self.target_plate_id] = [
            target_xy[0],
            target_xy[1],
            self.initial_target_z,
        ]
        self.current_cube_xy = cube_xy
        self.current_target_xy = target_xy
        self.current_cube_yaw = float(cube_yaw)
        self.current_target_yaw = 0.0
        self.current_push_t_coverage = 0.0
        if self.args.task_mode == "pick_place":
            mujoco.mj_forward(self.model, self.data)
            checks = [
                np.array([*cube_xy, red_grasp_hand_z + height])
                for height in (0.08, 0.04, 0.0)
            ]
            checks.append(np.array([*target_xy, self.args.target_top_z + 0.15]))
            if not all(self._layout_pose_clear(position) for position in checks):
                if attempt >= 24:
                    raise RuntimeError("Could not sample a collision-free reachable grasp layout after 25 attempts.")
                self.randomize_object_positions(attempt + 1)
                return
            self.layout_reachability = {
                "checked": True, "mode": "table",
                "grasp_hand_z_m": red_grasp_hand_z,
                "checked_poses": [position.tolist() for position in checks],
                "position_tolerance_m": 0.002, "joint_margin_rad": 0.08,
            }

    def _layout_pose_clear(self, target: np.ndarray) -> bool:
        """IK plus open-gripper collision checks in this exact sampled scene."""
        trial = mujoco.MjData(self.model)
        trial.qpos[:] = self.data.qpos
        trial.qpos[:7] = INITIAL_ARM_QPOS
        for name in ("finger_joint1", "finger_joint2"):
            trial.qpos[self.model.jnt_qposadr[self._joint_id(name)]] = 0.05
        mujoco.mj_forward(self.model, trial)
        desired = trial.xmat[self.hand_id].reshape(3, 3).copy()
        jacp = np.zeros((3, self.model.nv)); jacr = np.zeros_like(jacp)
        limits = self.model.jnt_range[:7]
        for _ in range(240):
            mujoco.mj_forward(self.model, trial)
            error = target - trial.xpos[self.hand_id]
            rotation = trial.xmat[self.hand_id].reshape(3, 3)
            angular = 0.5 * sum(np.cross(rotation[:, i], desired[:, i]) for i in range(3))
            if np.linalg.norm(error) < 0.002 and np.linalg.norm(angular) < 0.02:
                robot_ids = {self._body_id(name) for name in (
                    "link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7",
                    "hand", "left_finger", "right_finger")}
                for contact in trial.contact:
                    a, b = (int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
                    if (a in robot_ids or b in robot_ids) and contact.dist < -0.0005:
                        return False
                return True
            mujoco.mj_jacBody(self.model, trial, jacp, jacr, self.hand_id)
            jac = np.vstack((jacp[:, :7], jacr[:, :7]))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.002 * np.eye(6), np.r_[error, angular])
            trial.qpos[:7] = np.clip(trial.qpos[:7] + np.clip(dq, -0.06, 0.06), limits[:, 0] + 0.08, limits[:, 1] - 0.08)
        return False

    def _set_box_half_size(self, body_id: int, geom_id: int, half: float) -> None:
        self.model.geom_size[geom_id] = [half, half, half]
        # MuJoCo keeps both per-geom bounds and a separate BVH leaf. Updating
        # only geom_aabb still lets the BVH cull fingertip contacts on a box
        # enlarged beyond the XML size (notably the 68 mm cube).
        self.model.geom_aabb[geom_id] = [0.0, 0.0, 0.0, half, half, half]
        self.model.geom_rbound[geom_id] = np.sqrt(3.0) * half
        bvh_start = int(self.model.body_bvhadr[body_id])
        bvh_stop = bvh_start + int(self.model.body_bvhnum[body_id])
        for node in range(bvh_start, bvh_stop):
            if int(self.model.bvh_nodeid[node]) == geom_id:
                self.model.bvh_aabb[node] = self.model.geom_aabb[geom_id]
        mass = 0.1 * (half / 0.03) ** 3
        self.model.body_mass[body_id] = mass
        self.model.body_inertia[body_id] = [2 * mass * half * half / 3] * 3

    def _safe_xy(self, xy: np.ndarray, margin: float) -> bool:
        x, y = xy
        radius = float(np.hypot(x, y))
        return (0.34 <= radius <= self.args.safe_reach_radius
                and 0.1 + margin <= x <= 0.9 - margin
                and abs(y) <= 0.5 - margin)

    def _pose_reachable(self, xy: np.ndarray, hand_z: float | None = None) -> bool:
        """Verify an above-object grasp pose using the actual Panda Jacobian and joint limits."""
        trial = mujoco.MjData(self.model)
        trial.qpos[:7] = INITIAL_ARM_QPOS
        target = np.array([
            xy[0], xy[1],
            self.args.table_top_z + 0.15 if hand_z is None else hand_z,
        ])
        mujoco.mj_forward(self.model, trial)
        desired_rotation = trial.xmat[self.hand_id].reshape(3, 3).copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros_like(jacp)
        limits = self.model.jnt_range[:7]
        for _ in range(100):
            mujoco.mj_forward(self.model, trial)
            position_error = target - trial.xpos[self.hand_id]
            rotation = trial.xmat[self.hand_id].reshape(3, 3)
            orientation_error = 0.5 * sum(np.cross(rotation[:, i], desired_rotation[:, i]) for i in range(3))
            if np.linalg.norm(position_error) < 0.018 and np.linalg.norm(orientation_error) < 0.12:
                return True
            mujoco.mj_jacBody(self.model, trial, jacp, jacr, self.hand_id)
            jacobian = np.vstack((jacp[:, :7], jacr[:, :7]))
            delta = np.concatenate((position_error, orientation_error))
            dq = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.0025 * np.eye(6), delta)
            trial.qpos[:7] = np.clip(trial.qpos[:7] + np.clip(dq, -0.08, 0.08), limits[:, 0] + 0.08, limits[:, 1] - 0.08)
        return False

    def _stack_approach_stable(self, xy: np.ndarray, hand_z: float) -> bool:
        """Reject high approaches that put an arm link into the table."""
        trial = mujoco.MjData(self.model)
        q = INITIAL_ARM_QPOS.copy()
        trial.qpos[:7] = q
        mujoco.mj_forward(self.model, trial)
        desired_rotation = trial.xmat[self.hand_id].reshape(3, 3).copy()
        target = np.array([xy[0], xy[1], hand_z])
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros_like(jacp)
        limits = self.model.jnt_range[:7]
        solved = False
        for _ in range(220):
            trial.qpos[:7] = q
            mujoco.mj_forward(self.model, trial)
            position_error = target - trial.xpos[self.hand_id]
            rotation = trial.xmat[self.hand_id].reshape(3, 3)
            rotation_error = 0.5 * sum(
                np.cross(rotation[:, axis], desired_rotation[:, axis])
                for axis in range(3)
            )
            if (np.linalg.norm(position_error) < 0.0003
                    and np.linalg.norm(rotation_error) < 0.004):
                solved = True
                break
            mujoco.mj_jacBody(self.model, trial, jacp, jacr, self.hand_id)
            jacobian = np.vstack((jacp[:, :7], jacr[:, :7]))
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 0.002 * np.eye(6),
                np.r_[position_error, rotation_error],
            )
            q = np.clip(
                q + np.clip(delta, -0.06, 0.06),
                limits[:, 0] + 0.03, limits[:, 1] - 0.03,
            )
        if not solved:
            return False

        table_geom = self._geom_id("table_surface")
        robot_bodies = {
            self._body_id(name) for name in (
                "link0", "link1", "link2", "link3", "link4", "link5",
                "link6", "link7", "hand", "left_finger", "right_finger",
            )
        }
        for contact in trial.contact:
            if table_geom == contact.geom1:
                other = contact.geom2
            elif table_geom == contact.geom2:
                other = contact.geom1
            else:
                continue
            if (int(self.model.geom_bodyid[other]) in robot_bodies
                    and contact.dist < -0.0005):
                return False

        trial.ctrl[:7] = q
        trial.ctrl[7] = 255.0
        for name in ("finger_joint1", "finger_joint2"):
            joint_id = self._joint_id(name)
            trial.qpos[self.model.jnt_qposadr[joint_id]] = 0.05
        mujoco.mj_forward(self.model, trial)
        for _ in range(150):
            mujoco.mj_step(self.model, trial)
            for contact in trial.contact:
                if table_geom == contact.geom1:
                    other = contact.geom2
                elif table_geom == contact.geom2:
                    other = contact.geom1
                else:
                    continue
                if (int(self.model.geom_bodyid[other]) in robot_bodies
                        and contact.dist < -0.0005):
                    return False
        return bool(
            np.all(np.isfinite(trial.qpos))
            and np.linalg.norm(trial.xpos[self.hand_id] - target) < 0.025
        )
