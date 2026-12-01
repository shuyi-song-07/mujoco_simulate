"""DONE plus a bounded physics tail ends an episode, not the save click."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np

from simulation.mujoco.dual_arm.teleop_service import DualArmRecorder
from simulation.mujoco.dual_arm.recording_timeline import terminal_snapshot


class EpisodeCompletionTests(unittest.TestCase):
    def recorder(self, state='DONE'):
        r = DualArmRecorder.__new__(DualArmRecorder)
        r.recording = True
        r.paper_recording = True
        r.sampling_clock = object()
        r.session, r.control_epoch, r.tick = 'test', 4, 90
        r.started_at = 1.
        r.diagnostic = Mock()
        snapshot = {k: np.array([1.]) for k in ('state','action','qpos','qvel','ctrl','body_pos','body_quat')}
        snapshot.update(time=1.5, status={'task_state':state})
        r.controller = SimpleNamespace(get_status=lambda: snapshot['status'], snapshot=lambda: snapshot)
        return r

    def test_new_task_selects_its_own_recording_policy(self):
        from collection.config import recording_config
        from tasks.registry import get
        task = SimpleNamespace(id='new_push', config=get('push_t').config)
        with tempfile.TemporaryDirectory() as temp, patch('collection.config.ROOT', Path(temp)):
            root = Path(temp)
            (root/'config').mkdir()
            (root/'config/recording.json').write_text('{"cameras":["oblique"],"post_success_seconds":0.7}')
            folder = root/'collection'/task.id
            folder.mkdir(parents=True)
            policy = folder/'recording.json'
            policy.write_text('{"success_tail_mode":"repeat_success_frame","post_success_seconds":0.25}')
            recording = recording_config(task)['recording']
            self.assertEqual((recording['success_tail_mode'], recording['post_success_seconds']),
                             ('repeat_success_frame', .25))
            policy.write_text('{"success_tail_mode":"live_placement"}')
            self.assertEqual(recording_config(task)['recording']['post_success_seconds'], .7)
            policy.write_text('{"success_tail_mode":"unknown"}')
            with self.assertRaisesRegex(ValueError, 'unknown success_tail_mode'):
                recording_config(task)

    def test_done_freezes_once_and_keeps_unsaved_recording(self):
        r = self.recorder()
        with patch('simulation.mujoco.dual_arm.teleop_service.capture_paper') as capture:
            r.capture()
            boundary = dict(r.episode_end)
            r.capture(force=True)
            r.capture(diagnostics_only=True)
        self.assertEqual(capture.call_count, 1)
        self.assertTrue(r.recording)  # Save buttons still have an unsaved episode.
        self.assertEqual(r.episode_end, boundary)
        self.assertEqual(boundary['tick'],90)
        self.assertEqual(boundary['simulation_time'],1.5)
        self.assertEqual(boundary['reason'],'task_done')

    def test_release_without_done_does_not_end_episode(self):
        r=self.recorder('PREGRASP')
        with patch('simulation.mujoco.dual_arm.teleop_service.capture_paper') as capture:
            r.capture();r.capture()
        self.assertEqual(capture.call_count,2)
        self.assertIsNone(getattr(r,'episode_end',None))

    def test_tail_records_until_half_second_with_shared_boundary(self):
        r = self.recorder()
        snapshot = r.controller.snapshot()
        snapshot['status']['success_tail'] = {'seconds':.5, 'end_time':2.}
        with patch('simulation.mujoco.dual_arm.teleop_service.capture_paper') as capture:
            r.capture()
            self.assertIsNone(getattr(r, 'episode_end', None))
            snapshot['time'] = 1.98
            r.capture()
            self.assertIsNone(getattr(r, 'episode_end', None))
            snapshot['time'] = 2.
            r.capture()
            r.capture()
        self.assertEqual(capture.call_count, 3)
        self.assertEqual(r.episode_end['success']['simulation_time'], 1.5)
        self.assertEqual(r.episode_end['simulation_time'], 2.)
        self.assertEqual(r.episode_end['post_success_seconds'], .5)

    def test_push_t_repeats_success_inputs_for_30_frames_with_advancing_clocks(self):
        self.check_repeated_push('push_t')

    def test_push_h_repeats_both_arms_for_one_second_after_alignment(self):
        self.check_repeated_push('h_frame_push_align')

    def check_repeated_push(self, task):
        import io
        import json
        import queue
        import mujoco
        from collection.config import recording_config
        from simulation.mujoco.common.teleop_service import FixedPhaseSampler
        from tasks.runtime import create_controller
        from tasks.registry import get

        r = self.recorder()
        c = r.controller = create_controller(recording_config(get(task)))
        if task == 'push_t':
            pose = [*c.target_position[:2], .417, 1, 0, 0, 0]
        else:
            half_yaw = c.target_yaw / 2
            pose = [*c.target_position[:2], c.target_position[2] + .0002,
                    np.cos(half_yaw), 0, 0, np.sin(half_yaw)]
        c.data.qpos[c.object_qpos_adr:c.object_qpos_adr+7] = pose
        mujoco.mj_forward(c.model, c.data)
        r.sampling_clock = FixedPhaseSampler(30)
        r.telemetry = {}
        r.raw_file = io.StringIO()
        r.paper_events, r.record_commands = queue.Queue(), queue.Queue()
        r.frames = r.paper_event_dropped = 0
        r.pending_events = []
        r.capture()
        while not getattr(r, 'episode_end', None) and r.tick < 210:
            c.step(1/60)
            r.tick += 1
            r.action_event_id = str(r.tick)
            r.capture()
        self.assertIsNotNone(r.episode_end)
        self.assertAlmostEqual(r.episode_end['simulation_time'] - r.episode_success['simulation_time'], 1.)
        rows = [json.loads(line) for line in r.raw_file.getvalue().splitlines()]
        source = next(row for row in rows if row['tick'] == r.episode_success['tick'])
        if task == 'h_frame_push_align':
            self.assertTrue(source['status']['physical_contact']['task_completion']['task_success'])
            self.assertEqual((len(source['state']), len(source['action'])), (16, 14))
            self.assertEqual(set(source['hand_measurement_mask']), {'left', 'right'})
        self.assertEqual(r.tick, source['tick'])  # All copies exist on the first physical DONE tick.
        self.assertAlmostEqual(c.data.time, source['sim_time'])
        self.assertEqual(r.episode_end['wall_time_ms'], source['wall_time_ms'])
        self.assertEqual(r.episode_terminal_snapshot['status'], source['status'])
        copies = [row for row in rows if 'repeat_source_tick' in row]
        self.assertEqual(len(copies), 60)
        self.assertEqual(sum(row['frame_index'] is not None for row in copies), 30)
        for offset, row in enumerate(copies, 1):
            self.assertEqual(row['tick'], source['tick'] + offset)
            self.assertEqual(row['repeat_source_tick'], source['tick'])
            for field in source.keys() - {'tick', 'physics_tick', 'sim_time', 'frame_index', 'events'}:
                self.assertEqual(row[field], source[field], field)
        snapshots = []
        while not r.record_commands.empty():
            snapshots.append(r.record_commands.get()['snapshot'])
        for snapshot in snapshots[-30:]:
            for key in ('qpos', 'qvel', 'ctrl', 'body_pos', 'body_quat', 'state', 'action'):
                np.testing.assert_array_equal(snapshot[key], r.episode_terminal_snapshot[key])
        r.capture()
        self.assertTrue(r.record_commands.empty())

    def test_saved_terminal_uses_done_snapshot_not_later_physics(self):
        import json
        r=self.recorder()
        with patch('simulation.mujoco.dual_arm.teleop_service.capture_paper'):
            r.capture()
        r.controller.snapshot()['time']=100.
        r.frames=45;r.last_training_snapshot={'time':1.48,'qpos':np.array([1.])}
        r.paper_event_dropped=0;r.metadata=lambda outcome:{'outcome':outcome}
        with tempfile.TemporaryDirectory() as folder:
            r.pending=Path(folder)
            terminal_snapshot(r,'success')
            result=json.loads((r.pending/'terminal.json').read_text())
            self.assertEqual(result['time'],1.5)
            self.assertEqual(result['episode_end'],r.episode_end)

