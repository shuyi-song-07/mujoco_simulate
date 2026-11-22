import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dataset.migrate_storage import migrate
from dataset.common.storage import locations, resolve_raw, source_id, absolute_source


class StorageTests(unittest.TestCase):
    def test_migration_preserves_bytes_and_resolves_old_source_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);old=root/'datasets/task/session';(old/'meta').mkdir(parents=True)
            (old/'meta/info.json').write_text('{"source":true}',encoding='utf-8')
            (old/'video.mp4').write_bytes(b'unchanged original bytes')
            self.assertEqual(len(migrate(root)['moves']),1)
            self.assertTrue(old.is_dir())
            migrate(root,apply=True)
            target=locations(root)['raw']/'task/session/video.mp4'
            self.assertEqual(target.read_bytes(),b'unchanged original bytes')
            self.assertEqual(resolve_raw(old/'video.mp4',root),target)
            self.assertEqual(migrate(root)['moves'],[])

    def test_frozen_windows_source_identifiers_are_portable(self):
        self.assertTrue(absolute_source('D:\\capture\\session\\metadata.json'))
        self.assertTrue(absolute_source('/mnt/data/session/metadata.json'))
        self.assertFalse(absolute_source('episodes/session/arrays.npz'))
        self.assertEqual(source_id('D:\\capture\\session\\metadata.json'),'D:/capture/session/metadata.json')

    def test_migration_journal_write_failure_preserves_original(self):
        from dataset.manage_dataset import write_navigation
        for fail_at in (1, 2):
            with self.subTest(fail_at=fail_at), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);old=root/'datasets/task/session';(old/'meta').mkdir(parents=True)
                (old/'meta/info.json').write_text('{}',encoding='utf-8')
                original=old/'video.mp4';original.write_bytes(b'keep me')
                calls = 0
                def write(path, value):
                    nonlocal calls
                    calls += 1
                    if calls >= fail_at: raise PermissionError('journal unavailable')
                    return write_navigation(path, value)
                with patch('dataset.migrate_storage.write_navigation', side_effect=write):
                    with self.assertRaises(PermissionError): migrate(root, apply=True)
                self.assertEqual(original.read_bytes(), b'keep me')
                self.assertEqual(resolve_raw(original, root), original)
                self.assertEqual(len(migrate(root)['moves']), 1)
