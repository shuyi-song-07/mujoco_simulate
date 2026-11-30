"""HTTP playback, relocation and integrity boundaries of the read-only viewer."""
import hashlib
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

from dataset.common.viewer_server import ViewerStore, byte_range, make_viewer_server
from tasks.data_schema import SINGLE, descriptor


class ViewerServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pack = self.root / 'datasets/版本一'
        self.pack.mkdir(parents=True)
        self.raw_root = self.root / 'datasets_raw'
        self.raw = self.raw_root / 'capture/video.mp4'
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(b'original-video')
        self.video = self.pack / 'processed.mp4'
        self.video.write_bytes(bytes(range(64)))
        self.rows = [{
            'raw_frame_index': i, 'original_time_s': i / 30, 'keep': i != 1,
            'state_recorded': [.1] * 9, 'action_recorded': [.2] * 7,
            'session': 'capture', 'source_episode': 0, 'control_epoch': 0,
            'train_sequence_id': 0 if i != 1 else None,
        } for i in range(3)]
        self.index = self.pack / 'frames.jsonl'
        self.index.write_text('\n'.join(json.dumps(r) for r in self.rows), encoding='utf-8')
        self.manifest = {
            'pipeline_stage': 'training_pack', 'complete': True, 'task_id': 'single_panda_push',
            'engineering_only': True,
            **descriptor(SINGLE),
            'episodes': [{'key': 'capture/0', 'frames': 2, 'index_path': 'frames.jsonl',
                'source_ref': {'dataset_root': str(self.raw.parent)},
                'source_video': {'path': str(self.raw), 'fps': 30, 'start_s': 0},
                'source_fingerprints': [self.record(self.raw, str(self.raw))],
                'processed_video': {'path': 'processed.mp4'},
                'files': [self.record(self.index, 'frames.jsonl'), self.record(self.video, 'processed.mp4')]}]}
        self.save_manifest()

    @staticmethod
    def record(path, relative):
        return {'path': relative, 'size': path.stat().st_size,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    def save_manifest(self):
        (self.pack / 'manifest.json').write_text(json.dumps(self.manifest), encoding='utf-8')

    def server(self):
        server = make_viewer_server(self.pack, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def close():
            server.shutdown(); server.server_close(); thread.join()
        self.addCleanup(close)
        def request(path, *, method='GET', headers=None):
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            try:
                conn.request(method, path, headers=headers or {})
                response = conn.getresponse()
                return response.status, dict(response.getheaders()), response.read()
            finally:
                conn.close()
        return request

    def test_video_ranges_and_read_only_routes(self):
        request = self.server()
        self.assertTrue(json.loads(request('/api/manifest')[2])['engineering_only'])
        for header, expected in [('bytes=10-19', bytes(range(10, 20))),
                                 ('bytes=-3', bytes(range(61, 64))),
                                 ('bytes=61-', bytes(range(61, 64))),
                                 ('bytes=61-999', bytes(range(61, 64)))]:
            with self.subTest(header=header):
                status, headers, body = request('/media/0/processed', headers={'Range': header})
                self.assertEqual(status, 206)
                self.assertEqual(body, expected)
                self.assertEqual(headers['Content-Type'], 'video/mp4')
                self.assertEqual(int(headers['Content-Length']), len(expected))
        self.assertEqual(request('/media/0/processed', headers={'Range': 'bytes=64-'})[0], 416)
        for path in ('/../manifest.json', '/media/0/../frames.jsonl', '/%2e%2e/manifest.json', '/api/review'):
            self.assertEqual(request(path)[0], 404)
        self.assertEqual(request('/api/review', method='POST')[0], 405)
        self.assertEqual(request('/api/episode/99')[0], 404)

    def test_single_arm_metadata_and_missing_raw(self):
        # Remove only this test's generated original, preserving the processed package.
        self.raw.unlink()
        status, _, content = self.server()('/api/episode/0')
        self.assertEqual(status, 200)
        data = json.loads(content)
        self.assertEqual(data['arm_order'], ['left'])
        self.assertEqual(len(data['state_names']), 9)
        self.assertEqual(len(data['action_names']), 7)
        self.assertEqual(data['frame_map'], [0, 2])
        self.assertFalse(data['raw_available'])
        self.assertEqual(data['rows'][2]['state_recorded'], [.1] * 9)

    def test_gestures_follow_raw_rows_including_deleted_frames_without_raw_video(self):
        # Observation categories may differ from the action still being executed.
        self.rows[0]['auxiliary'] = {'left': {'category': 'Open_Palm', 'reason': 'recorded_category_no_score'}}
        self.rows[1]['auxiliary'] = {'left': {'category': 'Closed_Fist', 'reason': 'measurement_unavailable_or_not_causal'}}
        self.rows[2]['original_control_labels'] = {'interaction_modes': {'left': 'Z_CLOSE'}}
        self.rows[2]['evidence'] = {'accepted_intent': {'left': {'recorded_category': 'Closed_Fist'}}}
        self.index.write_text('\n'.join(json.dumps(r) for r in self.rows), encoding='utf-8')
        self.manifest['episodes'][0]['files'][0] = self.record(self.index, 'frames.jsonl')
        self.save_manifest()
        before = self.index.read_bytes()
        self.raw.unlink()  # Only this fixture's original video.
        status, _, content = self.server()('/api/episode/0')
        self.assertEqual(status, 200)
        data = json.loads(content)
        self.assertFalse(data['raw_available'])
        self.assertEqual(data['frame_map'], [0, 2])
        self.assertEqual(data['rows'][0]['gestures'], {'left': {'category': 'Open_Palm', 'reason': 'recorded_category_no_score'}})
        self.assertEqual(data['rows'][1]['gestures']['left']['category'], 'Closed_Fist')
        self.assertEqual(data['rows'][1]['gestures']['left']['reason'], 'measurement_unavailable_or_not_causal')
        self.assertFalse(data['rows'][1]['keep'])
        self.assertEqual(data['rows'][2]['gestures']['left'], {'category': None, 'reason': None})
        self.assertEqual(self.index.read_bytes(), before)

    def test_gesture_sides_are_not_substituted(self):
        from dataset.common.viewer_server import recorded_gestures
        row = {'auxiliary': {'left': {'category': 'ILoveYou'}, 'right': {'category': 'Closed_Fist'}}}
        self.assertEqual(recorded_gestures(row, ['left', 'right']), {
            'left': {'category': 'ILoveYou', 'reason': None},
            'right': {'category': 'Closed_Fist', 'reason': None}})
        self.assertEqual(list(recorded_gestures(row, ['left'])), ['left'])
        self.assertEqual(recorded_gestures({'auxiliary': None}, ['left'])['left']['category'], None)

    def test_relocated_raw_root_is_matched_by_relative_source_path(self):
        self.manifest['episodes'][0]['source_ref']['dataset_root'] = '/server/datasets_raw/capture'
        source = '/server/datasets_raw/capture/video.mp4'
        self.manifest['episodes'][0]['source_video']['path'] = source
        self.manifest['episodes'][0]['source_fingerprints'][0]['path'] = source
        self.save_manifest()
        store = ViewerStore(self.pack, raw_root=self.raw_root)
        self.assertEqual(store.raw_video(0), self.raw)

    def test_modified_rows_and_manifest_are_rejected(self):
        store = ViewerStore(self.pack)
        store.index(0)
        self.index.write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '文件与当前数据版本不一致'):
            store.index(0)
        self.manifest['task_id'] = 'changed'
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, '数据版本已变化'):
            store.episode(0)

    def test_curated_export_preview_preserves_saved_cuts_and_sources(self):
        ep = self.manifest['episodes'][0]
        source = '/Users/operator/datasets/capture/video.mp4'
        self.manifest.update(version='papera-curated-export-collection-v1',
                             pipeline_stage='curated_export_collection', training_ready=False)
        ep['kept_frames'] = ep.pop('frames')
        ep['raw_frames'] = 3
        ep['cut_video_path'] = ep.pop('processed_video')['path']
        ep['video_sources'] = [{**ep.pop('source_video'), 'path': source, 'camera': 'oblique'}]
        ep['source_ref']['dataset_root'] = '/Users/operator/datasets/capture'
        ep['source_fingerprints'][0]['path'] = source
        ep['index_sha256'] = ep.pop('files')[0]['sha256']
        self.save_manifest()
        before = (self.pack / 'manifest.json').read_bytes()
        store = ViewerStore(self.pack, raw_root=self.raw_root)
        data = store.index(0)
        self.assertEqual(data['frame_map'], [0, 2])
        self.assertTrue(data['raw_available'])
        self.assertEqual(store.raw_video(0), self.raw)
        self.assertEqual(store.media(0, 'processed'), self.video)
        request = self.server()
        self.assertEqual(json.loads(request('/api/manifest')[2])['episodes'][0]['frames'], 2)
        self.assertEqual(request('/media/0/processed', headers={'Range': 'bytes=0-3'})[2], bytes(range(4)))
        self.assertEqual(request('/api/review', method='POST')[0], 405)
        self.assertEqual((self.pack / 'manifest.json').read_bytes(), before)
        with self.assertRaises(ValueError):
            store.package_file(0, '../outside.mp4')
        self.index.write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '文件与当前数据版本不一致'):
            store.index(0)

    def test_package_paths_cannot_escape_the_dataset(self):
        with self.assertRaises(ValueError):
            ViewerStore(self.pack).package_file(0, '../outside.mp4')
        with self.assertRaises(ValueError):
            make_viewer_server(self.pack, host='0.0.0.0', port=0)

    def test_invalid_ranges(self):
        for value in ('bytes=-0', 'bytes=-', 'bytes=3-2', 'bytes=64-', 'bytes=0-1,5-6', 'items=0-1'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                byte_range(value, 64)
        self.assertEqual(byte_range(None, 0), (0, -1, False))


if __name__ == '__main__':
    unittest.main()
