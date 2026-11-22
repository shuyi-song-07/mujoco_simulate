"""A moved dataset must retain real rows, videos, training inputs and rollout metadata."""
import hashlib
import copy
import http.client
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from dataset.common import prepare_paper_dataset as prepared, training_pack
from dataset.common.viewer_server import make_viewer_server
from dataset.common.crop_video import verify_video
from tests.task3.test_single_view_prepared_pack import fixture


class ProcessedDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.run, self.original, self.split=fixture(self.root)
        with patch.object(prepared,'load_episode',return_value={'load_errors':[],'measurements':{}}):
            prepared.prepare(self.run,self.root/'prepared')
        self.pack=self.root/'datasets/processed_test'
        self.manifest=training_pack.build(self.root/'prepared',self.pack,split_file=self.split,width=64,height=48)

    def without_sources(self):
        moved=self.root/'another_machine/datasets/版本一'
        moved.parent.mkdir(parents=True)
        shutil.copytree(self.pack,moved)
        # Only this test's generated sources are hidden. No project data is moved.
        raw=self.root/'raw';target=self.root/'raw_unavailable'
        assert raw.resolve().is_relative_to(self.root.resolve()) and target.resolve().is_relative_to(self.root.resolve())
        raw.rename(target)
        self.pack=moved

    def test_copied_pack_loads_training_and_rollout_without_raw(self):
        from rollout.common.protocol import load_scene_provenance
        self.without_sources()
        checked=training_pack.verify(self.pack)
        key=self.manifest['episodes'][0]['key']
        item=training_pack.read_episode(self.pack,key,checked=checked)
        self.addCleanup(item['images']['oblique']._mmap.close)
        np.testing.assert_array_equal(item['arrays']['raw_frame_index'],[0,1,2,5,6,7])
        self.assertEqual(len(item['images']['oblique']),6)
        source=load_scene_provenance(self.pack)
        self.assertEqual(source['metadata_source'],'pack/sources.json')
        self.assertIsNone(source['raw_root'])
        self.assertEqual(source['demonstration_seeds'],[101,102])
        for ep in self.manifest['episodes']:
            verify_video(self.pack/ep['processed_video']['path'],6,30,64,48)

    def test_tampered_embedded_metadata_fails_even_lightweight_read(self):
        path=self.pack/'sources.json'
        content=json.loads(path.read_text(encoding='utf-8'))
        content['episodes'][0]['metadata_text']=content['episodes'][0]['metadata_text'].replace('101','901')
        prepared.write_json(path,content)
        with self.assertRaisesRegex(ValueError,'hash|changed'):
            training_pack.verify(self.pack,check_hashes=False)

    def rewrite_sources(self, transform):
        path=self.pack/'sources.json'
        content=json.loads(path.read_text(encoding='utf-8'))
        transform(content)
        prepared.write_json(path,content)
        manifest=json.loads((self.pack/'manifest.json').read_text(encoding='utf-8'))
        manifest['files']=[training_pack.file_record(path,self.pack) if r['path']=='sources.json' else r
                           for r in manifest['files']]
        prepared.write_json(self.pack/'manifest.json',manifest)

    def test_inventory_covers_unselected_failed_recordings_after_copy(self):
        from rollout.common.protocol import load_scene_provenance
        source=Path(self.original['episodes'][0]['source_ref']['metadata_path'])
        failed=json.loads(source.read_text(encoding='utf-8'))
        failed.update(seed=900,outcome='failure')
        path=self.root/'raw/rejected_session_failures/research/episode_000006_snapshots/episode_metadata.json'
        path.parent.mkdir(parents=True)
        prepared.write_json(path,failed)
        self.pack=self.root/'datasets/with_failed_sources'
        self.manifest=training_pack.build(self.root/'prepared',self.pack,split_file=self.split,width=64,height=48)
        self.without_sources()
        source=load_scene_provenance(self.pack)
        self.assertEqual(source['demonstration_seeds'],[101,102,900])
        self.assertEqual(len(source['sources']),2)
        self.assertEqual(len(source['raw_seed_sources']),3)

    def test_matching_seed_cannot_replace_the_selected_source_fingerprint(self):
        from rollout.common.protocol import load_scene_provenance
        self.rewrite_sources(lambda value:value['seed_sources'][0].update(sha256='0'*64))
        with self.assertRaisesRegex(ValueError,'seed inventory'):
            load_scene_provenance(self.pack)

    def test_duplicate_inventory_paths_are_rejected(self):
        self.rewrite_sources(lambda value:value['seed_sources'].append(copy.deepcopy(value['seed_sources'][0])))
        with self.assertRaisesRegex(ValueError,'duplicate source paths'):
            training_pack.verify(self.pack,check_hashes=False)

    def test_resume_preserves_the_already_frozen_collection_seed_inventory(self):
        source=Path(self.original['episodes'][0]['source_ref']['metadata_path'])
        failed=json.loads(source.read_text(encoding='utf-8'))
        failed.update(seed=900,outcome='failure')
        path=self.root/'raw/rejected_session_failures/research/episode_000006_snapshots/episode_metadata.json'
        path.parent.mkdir(parents=True)
        prepared.write_json(path,failed)
        destination=self.root/'datasets/interrupted_build'
        with patch.object(training_pack,'cache_video',side_effect=RuntimeError('simulated interrupted video build')):
            with self.assertRaisesRegex(RuntimeError,'simulated interrupted'):
                training_pack.build(self.root/'prepared',destination,split_file=self.split,width=64,height=48)
        frozen=json.loads((destination/'sources.json').read_text(encoding='utf-8'))
        self.assertIn(900,[record['seed'] for record in frozen['seed_sources']])
        # The already frozen seed stays excluded even if its rejected recording
        # is no longer available when the interrupted video build resumes.
        assert path.resolve().is_relative_to(self.root.resolve())
        path.unlink()
        training_pack.build(self.root/'prepared',destination,split_file=self.split,width=64,height=48,resume=True)
        resumed=json.loads((destination/'sources.json').read_text(encoding='utf-8'))
        self.assertEqual(resumed,frozen)

    def test_foreign_source_paths_are_provenance_only(self):
        from rollout.common.protocol import load_scene_provenance
        from dataset.common.storage import source_id
        self.without_sources()
        prefix=source_id(self.root)
        for style, destination in [('windows','Q:\\unavailable\\原件'),('linux','/unavailable/原件')]:
            with self.subTest(style=style):
                target=self.root/'relocated'/style
                shutil.copytree(self.pack,target)
                def rewrite(value):
                    if isinstance(value,dict):return {k:rewrite(v) for k,v in value.items()}
                    if isinstance(value,list):return [rewrite(v) for v in value]
                    if isinstance(value,str) and source_id(value).startswith(prefix+'/'):
                        suffix=source_id(value)[len(prefix):]
                        return destination+(suffix.replace('/','\\') if style=='windows' else suffix)
                    return value
                for name in ('manifest.json','prepared.manifest.json','sources.json','split.json'):
                    path=target/name
                    prepared.write_json(path,rewrite(json.loads(path.read_text(encoding='utf-8'))))
                manifest=json.loads((target/'manifest.json').read_text(encoding='utf-8'))
                manifest['files']=[training_pack.file_record(target/r['path'],target) for r in manifest['files']]
                manifest['binding']['prepared_manifest_sha256']=training_pack.sha256(target/'prepared.manifest.json')
                prepared.write_json(target/'manifest.json',manifest)
                checked=training_pack.verify(target)
                item=training_pack.read_episode(target,manifest['episodes'][0]['key'],checked=checked)
                item['images']['oblique']._mmap.close()
                source=load_scene_provenance(target)
                self.assertEqual(source['metadata_source'],'pack/sources.json')
                self.assertEqual(source['demonstration_seeds'],[101,102])

    def test_viewer_reads_real_data_without_raw_and_rejects_writes(self):
        self.without_sources()
        server=make_viewer_server(self.pack,port=0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        def close():server.shutdown();server.server_close();thread.join()
        self.addCleanup(close)
        def request(path,method='GET',headers=None):
            conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
            conn.request(method,path,headers=headers or {})
            response=conn.getresponse();result=(response.status,response.read());conn.close();return result
        status,body=request('/api/episode/0');self.assertEqual(status,200,body)
        value=json.loads(body);self.assertFalse(value['raw_available'])
        self.assertEqual(value['frame_map'],[0,1,2,5,6,7])
        self.assertEqual(value['rows'][2]['action_recorded'],[2.]*14)
        self.assertEqual(request('/media/0/raw')[0],404)
        status,body=request('/media/0/processed',headers={'Range':'bytes=0-31'})
        self.assertEqual((status,len(body)),(206,32))
        self.assertEqual(request('/api/review','POST')[0],405)
        self.assertEqual(request('/../sources.json')[0],404)
        self.assertFalse((self.pack/'reviews.json').exists())

    def test_frozen_original_video_is_available_and_tamper_is_rejected(self):
        from dataset.common.viewer_server import ViewerStore
        store=ViewerStore(self.pack)
        self.assertTrue(store.index(0)['raw_available'])
        path=Path(self.manifest['episodes'][0]['source_video']['path'])
        with path.open('ab') as stream:stream.write(b'changed')
        with self.assertRaises(ValueError):store.index(0)


if __name__=='__main__':unittest.main()
