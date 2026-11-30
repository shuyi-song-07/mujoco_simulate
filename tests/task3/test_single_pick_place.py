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

    def test_real_grasp_transport_plate_support_and_terminal_boundary(self):
        c = self.controller
        action = c.action_vector().copy()
        cube = c.data.xpos[c.object_id].copy()
        target = c.target_position.copy()
        half = c.model.geom_size[c.object_geom_id, 2]
        hand_z = max(.4 + half + .1034, .4 + 2*half + .075) + .001

        def move(xy, z, width, ticks):
            action[:3] = [*xy, z]
            action[6] = width
            for _ in range(ticks):
                if c.get_status()['success']:
                    break
                self.assertTrue(c.apply_action(action)['accepted'])
                c.step(1/60)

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
        move(target[:2], hand_z + .018, .1, 130)
        self.assertEqual(c.get_status()['task_state'], 'DONE')
        self.assertTrue(c.success_result['on_plate'])
        self.assertTrue(c.success_result['gripper_released'])
        tail = c.success_tail
        seconds = c.config['recording']['post_success_seconds']
        self.assertAlmostEqual(tail['end_time'] - tail['success_time'], seconds)
        self.assertEqual(tail['active'], seconds > 0)
        if seconds > 0:
            self.assertTrue(c.pause('command_timeout')['accepted'])
            self.assertTrue(tail['active'])
        self.assertFalse(c.apply_action(action)['accepted'])
        for _ in range(int(np.ceil(seconds * 60)) + 2):
            c.step(1/60)
        self.assertFalse(tail['active'])
        self.assertLessEqual(tail['end_time'], c.data.time)
        self.assertTrue(c.success_result['gripper_released'])
