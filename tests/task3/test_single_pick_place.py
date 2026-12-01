"""Registered single-arm pick/place and its metric gripper data contract."""
import unittest

import numpy as np

from collection.config import recording_config
from tasks.data_schema import PICK, SINGLE, schema_for
from tasks.registry import get
from tasks.runtime import create_controller
from simulation.mujoco.common.render_workers import restore_controller_snapshot


class SinglePickPlaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = recording_config(get('pick_place_variation'))
        cls.controller = create_controller(cls.config)

    def setUp(self):
        self.controller.reset(731001)

    def test_recenter_during_closing_holds_issued_width_and_lost_hand_pauses(self):
        c = self.controller
        def send(frame, mode, control, reason):
            stamp = 100000 + frame * 50
            telemetry = {'calibrated': True, 'hands': {'left': {'visible': True}},
                         'control_mode': control, 'pause_reason': reason}
            c.update_telemetry(telemetry)
            return c.apply_command({'command': 'continuous_input', 'eventId': f'pick-{frame}', 'sentAt': stamp,
                                    'control_protocol': 'gesture-rate-gripper-v3', 'interaction_modes': [mode],
                                    'mode': 'XY' if mode == 'XY_HOLD' else 'Z', 'release_intent': [False],
                                    'delta_task_m': {'left': [0., 0., 0.]}, 'telemetry': telemetry}, now_ms=stamp+10)

        self.assertTrue(send(0, 'Z_CLOSE', 'Z', 'z_motion')['accepted'])
        c.step(.05)
        width = c.left.gripper_command_width_m
        self.assertGreater(width, 0)
        self.assertLess(width, c.left.max_gripper_width_m)
        self.assertGreater(abs(c.state_vector()[-1] - width), 1e-5)
        targets = c.data.ctrl.copy()
        for frame in range(1, 12):
            reason = 'unknown_gesture' if frame <= 10 else 'gesture_mode_confirmation'
            reply = send(frame, 'HOLD', 'IDLE', reason)
            self.assertTrue(reply['accepted'])
            self.assertFalse(c.paused)
            self.assertEqual(c.mode_event_id, f'pick-{frame}')
            self.assertEqual(c.left.gripper_goal_width_m, width)
            self.assertEqual(reply['release_intent'], [False])
            c.step(.05)
            np.testing.assert_array_equal(c.data.ctrl, targets)

        self.assertTrue(send(12, 'XY_HOLD', 'XY', 'gesture_motion_baseline')['accepted'])
        np.testing.assert_array_equal(c.data.ctrl, targets)
        for frame, reason in enumerate(('hand_lost', 'operator_pause'), start=13):
            with self.subTest(reason=reason):
                self.assertTrue(send(frame, 'Z_CLOSE', 'Z', 'gesture_motion_baseline')['accepted'])
                c.step(.05)
                self.assertLess(c.left.gripper_command_width_m, width)
                reply = c.apply_command({'command': 'pause', 'reason': reason})
                self.assertTrue(reply['accepted'])
                held = c.data.ctrl.copy()
                c.step(.30)
                self.assertTrue(c.paused)
                self.assertEqual(c.pause_reason, reason)
                np.testing.assert_array_equal(c.data.ctrl, held)

        self.assertTrue(send(15, 'Z_CLOSE', 'Z', 'gesture_motion_baseline')['accepted'])
        c.step(.30)
        self.assertTrue(c.paused)
        self.assertEqual(c.pause_reason, 'stale_control')

    def test_seeded_layout_and_snapshot_restore(self):
        c = self.controller
        self.assertEqual(schema_for(c.config), PICK)
        self.assertEqual(schema_for(get('push_t').manifest), SINGLE)
        snap = c.snapshot()
        self.assertEqual(len(snap['initial_state']['layout']), 4)
        self.assertEqual(c.state_vector().shape, (9,))
        self.assertEqual(c.action_vector().shape, (7,))
        self.assertAlmostEqual(c.action_vector()[-1], .1)
        c.reset(731002)
        self.assertFalse(np.array_equal(c.snapshot()['box_half_sizes_m'], snap['box_half_sizes_m']))
        restore_controller_snapshot(c, snap)
        for item, half in zip(snap['initial_state']['layout'], snap['box_half_sizes_m'], strict=True):
            body = c.layout._body_id(item['name'])
            self.assertAlmostEqual(c.model.geom_size[c.model.body_geomadr[body], 0], half)
        c.reset(731001)
        np.testing.assert_allclose(c.snapshot()['box_half_sizes_m'], snap['box_half_sizes_m'])
        self.assertFalse(c.get_status()['success'])
        self.assertFalse(c.apply_action(c.action_vector(), schema_version=SINGLE.version)['accepted'])

    def test_open_command_alone_cannot_start_the_live_tail(self):
        import mujoco
        c = self.controller
        cube = c.model.geom('object_geom').id
        plate = c.model.geom('target_plate_geom').id
        z = c.data.geom_xpos[plate, 2] + c.model.geom_size[plate, 1] + c.model.geom_size[cube, 2]
        c.data.qpos[c.object_qpos_adr:c.object_qpos_adr + 3] = [*c.target_position[:2], z - .00001]
        c.data.qpos[c.left.finger_qpos_indices] = .03
        mujoco.mj_forward(c.model, c.data)
        from tasks.pick_place_variation.success import PlateMonitor
        recorded = c.config['recording']
        repeated = PlateMonitor(c.config, recording={**recorded, 'success_tail_mode': 'repeat_success_frame'})
        historical = PlateMonitor(c.config, recording={'success_tail_mode': 'live_placement', 'post_success_seconds': 1.})
        historical.update(c)
        repeated.update(c)
        c.success_monitor.update(c)
        c.data.time += 2
        evidence = c.success_monitor.update(c)
        self.assertTrue(evidence['on_plate'])
        self.assertEqual(evidence['criterion'], 'plate_support_open80_live_tail_v1')
        self.assertEqual(historical.criterion, 'plate_support_open60_live_tail_v1')
        self.assertEqual(historical.update(c)['placement_time'], c.data.time)
        self.assertIsNone(evidence['placement_time'])
        self.assertFalse(repeated.update(c)['success'])
        c.data.qpos[c.left.finger_qpos_indices] = .03999
        self.assertIsNone(c.success_monitor.update(c)['placement_time'])
        self.assertFalse(repeated.update(c)['success'])
        c.data.qpos[c.left.finger_qpos_indices] = .04
        self.assertTrue(repeated.update(c)['success'])
        self.assertEqual(c.success_monitor.update(c)['placement_time'], c.data.time)
        c.data.time += .99
        self.assertFalse(c.success_monitor.update(c)['success'])
        c.data.time += .01
        self.assertTrue(c.success_monitor.update(c)['success'])

    def test_real_grasp_transport_plate_support_and_terminal_boundary(self):
        c = self.controller
        action = c.action_vector().copy()
        cube = c.data.xpos[c.object_id].copy()
        target = c.target_position.copy()
        half = c.model.geom_size[c.object_geom_id, 2]
        hand_z = max(.4 + half + .1034, .4 + 2*half + .075) + .001
        live_tail = []

        def move(xy, z, width, ticks):
            action[:3] = [*xy, z]
            action[6] = width
            for _ in range(ticks):
                if c.get_status()['success']:
                    break
                self.assertTrue(c.apply_action(action)['accepted'])
                c.step(1/60)
                if c.success_tail:
                    live_tail.append((c.data.time, c.state_vector()[-1], c.get_status()['success']))

        move(cube[:2], .65, .1, 150)
        move(cube[:2], hand_z, .1, 100)
        move(cube[:2], hand_z, 0, 110)
        self.assertTrue(all(c.contacts['left_fingers']))
        move(cube[:2], .66, 0, 120)
        self.assertGreater(c.data.xpos[c.object_id, 2] - cube[2], .08)
        self.assertFalse(c.get_status()['success'])
        move(target[:2], .66, 0, 160)
        self.assertFalse(c.success_result['touching_plate'])
        move(target[:2], hand_z + .018, 0, 90)
        self.assertFalse(c.get_status()['success'])
        move(target[:2], hand_z + .018, .1, 180)
        self.assertEqual(c.get_status()['task_state'], 'DONE')
        self.assertTrue(c.success_result['on_plate'])
        self.assertTrue(c.success_result['gripper_released'])
        tail = c.success_tail
        seconds = c.config['recording']['post_success_seconds']
        self.assertAlmostEqual(tail['end_time'] - tail['success_time'], seconds)
        self.assertEqual(seconds, 1.0)
        self.assertFalse(tail['active'])
        self.assertAlmostEqual(live_tail[-1][0] - live_tail[0][0], 1.0)
        self.assertTrue(all(not done for _, _, done in live_tail[:-1]))
        self.assertGreaterEqual(live_tail[0][1], .8 * c.left.max_gripper_width_m)
        self.assertGreater(live_tail[-1][1], live_tail[0][1])
        self.assertFalse(c.apply_action(action)['accepted'])
        self.assertAlmostEqual(tail['end_time'], c.data.time)
        self.assertTrue(c.success_result['gripper_released'])
