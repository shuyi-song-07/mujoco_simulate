"""Recorded-row migration preserves its source and works without source paths."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset.common.crop_video import render_rgb
from dataset.common.training_pack import file_record, write_json
from dataset.pick_place_variation import recorded_pack as pack


ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    source, raw = root/'old_pack', root/'old_raw'
    source.mkdir(); raw.mkdir()
    (raw/'data').mkdir(); (raw/'hand_trajectories').mkdir()
    entries, parquet, positions = [], [], []
    for eid, n in enumerate((3, 4)):
        key = f'episode_{eid:06d}'
        folder = source/'episodes'/key
        folder.mkdir(parents=True)
        state = np.arange(n*9, dtype=np.float32).reshape(n, 9)/100
        state[:, -1] = .10000095  # Preserve finite measurement overshoot.
        action = np.arange(n*7, dtype=np.float32).reshape(n, 7)/100
        action[:, 3] = [-np.pi, np.pi, -np.pi, np.pi][:n]
        action[:, -1] = np.resize(np.array([0., 255.], np.float32), n)
        times = (np.arange(n)/30).astype(np.float32).astype(np.float64)
        arrays = dict(state=state, action=action, action_mask=np.ones(n, bool),
                      raw_frame_index=np.arange(n), original_time_s=times,
                      training_frame_index=np.arange(n), training_time_s=np.arange(n)/30,
                      train_sequence_id=np.zeros(n, np.int64), sequence_frame_index=np.arange(n),
                      sequence_time_s=np.arange(n)/30, category_id=np.zeros((n, 2), np.int64),
                      category_mask=np.zeros((n, 2), bool), hand_normalized=np.zeros((n, 2, 21, 3), np.float32),
                      task_geometry_mask=np.zeros((n, 2), bool), stage_id=np.zeros(n, np.int64),
                      actual_done=np.zeros(n, bool), source_control_tick=np.full(n, -1),
                      action_control_tick=np.full(n, -1), control_epoch=np.zeros(n, np.int64),
                      action_time_s=times, **{'raw/observation.gesture': np.arange(n, dtype=np.int64),
                                            'raw/observation.raw_wrist_uv': np.arange(n*2).reshape(n, 2)/10})
        np.savez(folder/'arrays.npz', **arrays)
        image = np.zeros((n, 480, 640, 3), dtype=np.uint8)
        image[..., eid] = np.arange(n, dtype=np.uint8)[:, None, None]*30
        np.save(folder/'overview.npy', image)
        layout = dict(episode_index=eid, outcome='success', frames=n, source_dataset=f'session_{eid}',
                      cube_xy_m=[.4, -.1], target_plate_xy_m=[.5, .2], cube_yaw_rad=.2,
                      target_yaw_rad=0., layout=[dict(name='cube', xy_m=[.4, -.1], z_m=.43,
                                                   half_size_m=.03, yaw_rad=.2, stacked_on=None)])
        write_json(folder/'initial_layout.json', layout)
        positions.append(layout)
        video = raw/'episode_videos'/key/'overview.mp4'
        render_rgb(folder/'overview.npy', video, 30)
        # Asynchronous final sample at frame n must survive, even without frame n.
        (raw/f'hand_trajectories/episode-{eid:06d}.jsonl').write_text(
            json.dumps({'sample_index': 0, 'frame_index_at_receive': n, 'raw_wrist_uv': None})+'\n', encoding='utf-8')
        entries.append(dict(key=key, episode_id=eid, session_id=f'session_{eid}', frames=n,
                            arrays=f'episodes/{key}/arrays.npz', rgb=f'episodes/{key}/overview.npy',
                            initial_layout=f'episodes/{key}/initial_layout.json', source_outcome='success',
                            split='train' if eid == 0 else 'val'))
        for i in range(n):
            parquet.append({'episode_index': eid, 'frame_index': i, 'observation.state': state[i].tolist(),
                            'action': action[i].tolist(), 'timestamp': times[i],
                            'observation.gesture': i, 'observation.raw_wrist_uv': arrays['raw/observation.raw_wrist_uv'][i].tolist()})
    pq.write_table(pa.Table.from_pylist(parquet), raw/'data/rows.parquet')
    (raw/'episode_videos/initial_positions.jsonl').write_text(
        ''.join(json.dumps(row)+'\n' for row in positions), encoding='utf-8')
    write_json(raw/'hand_delta_filter.json', {'filter': 'causal_segment_ema', 'alpha': .5})
    write_json(raw/'merge_manifest.json', {'original': True})
    manifest = dict(version=pack.SOURCE_VERSION, sequence_contract=pack.SEQUENCE_VERSION,
                    action_alignment=pack.ALIGNMENT, complete=True, task_id=pack.TASK,
                    task_binding={'historical': True}, engineering_only=False, cameras=['overview'],
                    state_dim=9, action_dim=7, cropping_applied=False,
                    config={'image_width': 640, 'image_height': 480, 'fps': 30},
                    episodes=entries, total_frames=7, source={'raw_path': str(raw), 'revision': 'frozen'},
                    split={'train': [entries[0]['key']], 'val': [entries[1]['key']],
                           'train_sessions': ['session_0'], 'val_sessions': ['session_1']})
    write_json(source/'manifest.json', manifest)
    return source, raw


class RecordedPickPackTests(unittest.TestCase):
    def setUp(self):
        checks = ROOT/'.local/checks/recorded_pick_pack_tests'
        checks.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=checks)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source, self.raw = fixture(self.root)
        self.output = self.root/'portable'

    def build(self):
        with patch('tasks.pick_place_variation.recorded_source.freeze_runtime_scene',
                   return_value={'gripper_max_width_m': .1, 'capture_seed_inventory_complete': False}):
            self.manifest = pack.build(self.source, self.output, source_raw=self.raw,
                                      expected_episodes=2, expected_frames=7, engineering=True)
        return self.manifest

    def test_moved_pack_preserves_rows_sources_unknown_seed_and_metre_conversion(self):
        self.build()
        original_manifest = (self.source/'manifest.json').read_bytes()
        self.source.rename(self.root/'old_pack_unavailable')
        self.raw.rename(self.root/'old_raw_unavailable')
        moved = self.root/'moved'
        self.output.rename(moved)
        result = pack.verify_contents(moved, self.manifest)
        self.assertEqual((result['episodes'], result['frames'], result['gaps']), (2, 7, 0))
        self.assertEqual((moved/'source_pack/manifest.json').read_bytes(), original_manifest)
        frozen = json.loads((moved/'sources.json').read_text('utf-8'))
        self.assertEqual(frozen['known_capture_seeds'], [])
        self.assertEqual(self.manifest['split']['val'], [])
        self.assertFalse(self.manifest['training_ready'])
        for entry in self.manifest['episodes']:
            item = pack.read_episode(moved, entry['key'], self.manifest)
            try:
                values = item['arrays']
                np.testing.assert_array_equal(values['action'][:, :6], values['raw/action'][:, :6])
                np.testing.assert_array_equal(values['action'][:, 6], values['raw/action'][:, 6]*.1/255)
                self.assertTrue(np.all(values['state'][:, -1] > .1))
                self.assertEqual(values['category_mask'].shape, (entry['frames'], 1))
                self.assertEqual(values['raw/legacy_pack/category_mask'].shape, (entry['frames'], 2))
                self.assertTrue(np.all(values['control_epoch'] == -1))
                self.assertTrue(all(row['physics_time_s'] is None for row in item['rows']))
                self.assertEqual(item['rows'][-1]['raw_frame_index'], entry['frames']-1)
            finally:
                item['images']['oblique']._mmap.close()
            text = (moved/f"source_dataset/hand_trajectories/episode-{entry['episode_id']:06d}.jsonl").read_text('utf-8')
            self.assertEqual(json.loads(text)['frame_index_at_receive'], entry['frames'])

    def test_incorrect_source_action_fails_before_any_output(self):
        path = self.source/'episodes/episode_000000/arrays.npz'
        arrays = pack._arrays(path)
        arrays['action'][0, 0] += 1
        np.savez(path, **arrays)
        with self.assertRaisesRegex(ValueError, 'parquet/Pack'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_rehashed_unit_or_row_changes_are_rejected(self):
        self.build()
        entry = self.manifest['episodes'][0]
        path = self.output/entry['arrays_path']
        arrays = pack._arrays(path)
        arrays['action'][:, 6] = arrays['raw/action'][:, 6]  # Wrong public unit.
        np.savez_compressed(path, **arrays)
        entry['files'] = [file_record(path, self.output) if row['path'] == entry['arrays_path'] else row
                          for row in entry['files']]
        with self.assertRaisesRegex(ValueError, 'gripper unit conversion'):
            pack.verify_contents(self.output, self.manifest, check_hashes=False)

    def test_missing_asynchronous_log_and_changed_frozen_sources_are_rejected(self):
        self.build()
        sources = self.output/'sources.json'
        value = json.loads(sources.read_text('utf-8'))
        value['known_capture_seeds'] = [0]
        write_json(sources, value)
        changed = copy.deepcopy(self.manifest)
        changed['files'] = [file_record(sources, self.output) if row['path'] == 'sources.json' else row
                            for row in changed['files']]
        with self.assertRaisesRegex(ValueError, 'provenance changed'):
            pack.verify_contents(self.output, changed, check_hashes=False)
        log = self.output/'source_dataset/hand_trajectories/episode-000000.jsonl'
        log.unlink()
        with self.assertRaisesRegex(ValueError, 'file changed|hash mismatch'):
            pack.verify_contents(self.output, self.manifest, check_hashes=False)


if __name__ == '__main__':
    unittest.main()
