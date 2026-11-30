"""Rollout uses the same physical domain and original collection provenance."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset.task3 import prepare_paper_dataset as prepared
from dataset.task3 import training_pack
from dataset.task3.merge_prepared import merge_prepared
from rollout.protocol import (CONFIG_VALIDATION_RENDER_COMPATIBILITY, _digest,
                              load_scene_provenance, verify_oblique_camera)
from simulation.mujoco.dual_arm.action_contract import STATE_NAMES, ACTION_NAMES_V2
from simulation.mujoco.dual_arm.config import config_hash
from simulation.mujoco.dual_arm.render_identity import render_identity
from tests.task3.merge_prepared_fixture import source_prepared_fixture


class RolloutCollectionSourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='rollout_collection_sources_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw_root = self.root / 'sources'
        context = source_prepared_fixture(self.raw_root)
        self.sources = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        seed = 100
        for path in self.sources['roots']:
            manifest = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
            for episode in manifest['episodes']:
                metadata_path = Path(episode['source_ref']['metadata_path'])
                metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
                seed += 1
                metadata.update(seed=seed, outcome='success',
                    state_names=STATE_NAMES, action_names=ACTION_NAMES_V2,
                    action_units=['m','m','m','rad','rad','rad','m']*2,
                    config_hash=config_hash(metadata['config']),
                    render_identity=render_identity(metadata['config']))
                prepared.write_json(metadata_path, metadata)
                for record in episode['source_fingerprints']:
                    if Path(record['path']) == metadata_path:
                        record.update(sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
                            size=metadata_path.stat().st_size, mtime_ns=metadata_path.stat().st_mtime_ns)
            prepared.write_json(path/'manifest.json', manifest)
        self.prepared = self.root/'merged'
        merge_prepared(self.sources['roots'], self.prepared, split_file=self.sources['split'])
        self.pack = self.root/'pack'
        self.manifest = training_pack.build(self.prepared, self.pack,
            split_file=self.sources['split'], width=64, height=48)

    def test_verified_collection_threshold_groups_load_one_physical_domain(self):
        source = load_scene_provenance(self.pack)
        self.assertEqual(len(source['sources']), 4)
        self.assertEqual(source['demonstration_seeds'], [101,102,103,104])
        self.assertEqual(source['config']['task_binding'], self.manifest['task_binding'])
        self.assertEqual(source['training_cameras'], ['oblique'])
        self.assertEqual(source['source_task_bindings'], self.manifest['source_task_bindings'])

    def test_union_remains_usable_without_original_raw_or_prepared(self):
        target=self.root/'unavailable_original_sources'
        assert self.raw_root.resolve().is_relative_to(self.root.resolve())
        assert target.resolve().is_relative_to(self.root.resolve())
        self.raw_root.rename(target)
        training_pack.verify(self.pack)
        source=load_scene_provenance(self.pack)
        self.assertEqual(source['demonstration_seeds'],[101,102,103,104])
        self.assertEqual(source['metadata_source'],'pack/sources.json')

    def test_union_identifiers_accept_windows_and_linux_source_paths(self):
        from dataset.common.merge_prepared import validate_manifest
        from dataset.common.storage import source_id
        original=json.loads((self.prepared/'manifest.json').read_text(encoding='utf-8'))
        prefix=source_id(self.root)
        for style, destination in [('windows','Q:\\unavailable\\原件'),('linux','/unavailable/原件')]:
            with self.subTest(style=style):
                def rewrite(value):
                    if isinstance(value,dict):return {k:rewrite(v) for k,v in value.items()}
                    if isinstance(value,list):return [rewrite(v) for v in value]
                    if isinstance(value,str) and source_id(value).startswith(prefix+'/'):
                        suffix=source_id(value)[len(prefix):]
                        return destination+(suffix.replace('/','\\') if style=='windows' else suffix)
                    return value
                validated=validate_manifest(rewrite(original))
                self.assertEqual(len(validated['episodes']),4)

    def test_merge_reads_migrated_raw_and_preserves_original_identifiers(self):
        import dataset.common.merge_prepared as merger
        moves=[]
        for source in self.sources['roots']:
            raw=source.parent/'raw';moved=source.parent/'datasets_raw'
            assert raw.resolve().is_relative_to(self.root.resolve())
            assert moved.resolve().is_relative_to(self.root.resolve())
            raw.rename(moved)
            moves.append((raw.resolve(),moved.resolve()))
        def resolve(value):
            path=Path(value).resolve()
            for old,new in moves:
                if path==old or old in path.parents:return new/path.relative_to(old)
            return path
        with patch.object(merger,'resolve_raw',side_effect=resolve):
            result=merger.merge_prepared(self.sources['roots'],self.root/'merged_after_move',
                                        split_file=self.sources['split'])
        self.assertEqual(result['dataset_collection_compatibility']['groups'],
                         self.manifest['dataset_collection_compatibility']['groups'])

    def test_raw_source_binding_cannot_be_reassigned(self):
        altered = copy.deepcopy(self.manifest)
        altered['episodes'][-1]['source_task_binding'] = self.sources['canonical_binding']
        prepared.write_json(self.pack/'manifest.json', altered)
        with self.assertRaises(ValueError):
            load_scene_provenance(self.pack)

    def test_forged_same_domain_ledger_cannot_change_the_physical_scene(self):
        for name in ('manifest.json', 'prepared.manifest.json'):
            path = self.pack/name
            value = json.loads(path.read_text(encoding='utf-8'))
            value['dataset_collection_compatibility']['groups'][-1][
                'frozen_collection_config']['scene']['table_top_z'] += .01
            prepared.write_json(path, value)
        with self.assertRaises(ValueError):
            load_scene_provenance(self.pack)

    def test_changed_raw_metadata_cannot_change_frozen_rollout(self):
        path = Path(self.manifest['episodes'][-1]['source_ref']['metadata_path'])
        value = json.loads(path.read_text(encoding='utf-8'))
        value['config']['training_camera']['distance'] += .01
        prepared.write_json(path, value)
        source = load_scene_provenance(self.pack)
        self.assertEqual(source['config']['training_camera']['distance'], value['config']['training_camera']['distance'] - .01)

    def audited_camera_source(self):
        episode = self.manifest['episodes'][-1]
        metadata = json.loads(Path(episode['source_ref']['metadata_path']).read_text(encoding='utf-8'))
        identity = metadata['render_identity']
        rule = CONFIG_VALIDATION_RENDER_COMPATIBILITY
        identity['source_files_sha256'][rule['path']] = rule['recorded_sha256']
        identity['source_files_sha256']['config/collection.json'] = metadata['task_binding']['sources']['config/collection.json']
        self.update_identity_digest(identity)
        return episode, metadata

    @staticmethod
    def update_identity_digest(identity):
        identity['identity_sha256'] = _digest({key:value for key,value in identity.items() if key != 'identity_sha256'})

    def test_only_audited_validation_change_has_explicit_camera_proof(self):
        episode, metadata = self.audited_camera_source()
        proof = verify_oblique_camera(episode, metadata,
            collection_union=self.manifest['dataset_collection_compatibility'])
        self.assertTrue(proof['compatibility']['verified'])
        self.assertIn(CONFIG_VALIDATION_RENDER_COMPATIBILITY,
            proof['compatibility']['source_compatibility'])
        self.assertEqual(proof['render_identity'], metadata['render_identity'])
        with self.assertRaises(ValueError):
            verify_oblique_camera(episode, metadata)

    def test_unreviewed_source_change_does_not_enter_render_compatibility(self):
        episode, metadata = self.audited_camera_source()
        metadata['render_identity']['source_files_sha256'][CONFIG_VALIDATION_RENDER_COMPATIBILITY['path']] = 'f'*64
        self.update_identity_digest(metadata['render_identity'])
        with self.assertRaisesRegex(ValueError, 'Unreviewed'):
            verify_oblique_camera(episode, metadata,
                collection_union=self.manifest['dataset_collection_compatibility'])

    def test_camera_change_cannot_hide_behind_audited_source_compatibility(self):
        episode, metadata = self.audited_camera_source()
        metadata['render_identity']['actual_fovy_degrees'] += 1
        self.update_identity_digest(metadata['render_identity'])
        with self.assertRaisesRegex(ValueError, 'camera/physics/assets'):
            verify_oblique_camera(episode, metadata,
                collection_union=self.manifest['dataset_collection_compatibility'])

    def audited_tray_controller_source(self):
        episode, metadata = self.audited_camera_source()
        metadata['render_identity']['source_files_sha256'][
            'simulation/mujoco/dual_arm/task_controller.py'] = (
            '23bad8440fc843f110619e50b1737fd1bc4c370a5500f85b7fdb996e3de2bd91')
        self.update_identity_digest(metadata['render_identity'])
        return episode, metadata

    def test_recorded_open_tray_controller_has_audited_render_proof(self):
        episode, metadata = self.audited_tray_controller_source()
        proof = verify_oblique_camera(episode, metadata,
            collection_union=self.manifest['dataset_collection_compatibility'])
        rules = proof['compatibility']['source_compatibility']
        self.assertTrue(any(r['rule'] == 'tray-open-reset-and-push-capability-metadata-only' for r in rules))
        self.assertEqual(proof['render_identity'], metadata['render_identity'])

    def test_pre_declaration_tray_renderer(self):
        from common.layout import MANIFEST
        transitions = json.loads(MANIFEST.read_text(encoding='utf-8'))['xy_hold_declaration']
        episode, metadata = self.audited_camera_source()
        identity = metadata['render_identity']
        for path, (before, _) in transitions.items():
            if path in identity['source_files_sha256']:
                identity['source_files_sha256'][path] = before
        self.update_identity_digest(identity)
        result = verify_oblique_camera(episode, metadata, collection_union=self.manifest['dataset_collection_compatibility'])
        changes = result['compatibility']['source_compatibility']
        self.assertIn('collection/tray_to_platform/adapter.py',
                      {row['path'] for row in changes if row['rule'] == 'task-declared-independent-xy-hold'})

    def test_controller_compatibility_rejects_closed_initial_gripper(self):
        episode, metadata = self.audited_tray_controller_source()
        metadata['config']['scene']['initial_gripper'] = 'closed'
        identity = render_identity(metadata['config'])
        identity['source_files_sha256']['config/collection.json'] = metadata['task_binding']['sources']['config/collection.json']
        identity['source_files_sha256']['simulation/mujoco/dual_arm/task_controller.py'] = (
            '23bad8440fc843f110619e50b1737fd1bc4c370a5500f85b7fdb996e3de2bd91')
        self.update_identity_digest(identity)
        metadata['render_identity'] = identity
        with self.assertRaisesRegex(ValueError, 'Unreviewed rendering controller'):
            verify_oblique_camera(episode, metadata,
                collection_union=self.manifest['dataset_collection_compatibility'])

    def test_controller_compatibility_rejects_unknown_current_source(self):
        episode, metadata = self.audited_tray_controller_source()
        current = render_identity(metadata['config'])
        current['source_files_sha256']['simulation/mujoco/dual_arm/task_controller.py'] = 'f'*64
        with patch('simulation.mujoco.dual_arm.render_identity.render_identity', return_value=current):
            with self.assertRaises(ValueError):
                verify_oblique_camera(episode, metadata,
                    collection_union=self.manifest['dataset_collection_compatibility'])

    def test_controller_compatibility_does_not_hide_camera_change(self):
        episode, metadata = self.audited_tray_controller_source()
        metadata['render_identity']['actual_fovy_degrees'] += 1
        self.update_identity_digest(metadata['render_identity'])
        with self.assertRaisesRegex(ValueError, 'camera/physics/assets'):
            verify_oblique_camera(episode, metadata,
                collection_union=self.manifest['dataset_collection_compatibility'])


if __name__ == '__main__':
    unittest.main()
