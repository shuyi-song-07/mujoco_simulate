"""An explicit all-train extension preserves Last and never invents Best."""
import copy
import hashlib
import math
from pathlib import Path
import tempfile
import unittest

import torch

from training.act.train import (CHECKPOINT_VERSION, canonical_hash, json_write,
                                load_extension_source, validate_extension_config, run)
from training.protocol import VERSION

ROOT = Path(__file__).resolve().parents[2]


class FixedLastContinuationTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / '.local/checks/act_budget_extension_20261118'
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'checkpoints').mkdir()
        self.config = {'steps': 60000, 'experiment_protocol': VERSION}
        split = {'version': 'papera-all-train-v1', 'train': ['a'], 'val': [], 'val_sessions': []}
        binding = {'split': split, 'train_keys': ['a'], 'stats': {'training_keys': ['a']}}
        fields = {'model_source_sha256': 'act_model.py', 'reader_source_sha256': 'pack_data.py',
                  'normalizer_source_sha256': 'data.py', 'trainer_source_sha256': 'train.py',
                  'engine_source_sha256': 'engine.py'}
        provenance = {'config': self.config, 'variant': 'baseline', 'pack_binding': binding,
                      'engineering_overfit': False, 'validation_scope': 'none_all_train',
                      **{k: hashlib.sha256((ROOT/'training/act'/v).read_bytes()).hexdigest()
                         for k,v in fields.items()}}
        signature = canonical_hash(provenance)
        doc = {'signature': signature, 'provenance': provenance, 'runtime': {}}
        for name, value in [('run',doc),('config',self.config),('pack_binding',binding),
                            ('split',split),('stats',binding['stats']),
                            ('completion',{'completed': True,'step':60000,'target_steps':60000})]:
            json_write(self.root/f'{name}.json', value)
        self.checkpoint = {'version': CHECKPOINT_VERSION, 'signature':signature,
            'provenance':provenance, 'step':60000, 'best_prior_action_l1':math.inf,
            'optimizer':{'param_groups':[{'lr':1e-5},{'lr':1e-5}]}}
        self.path = self.root/'checkpoints/last.pt'
        torch.save(self.checkpoint,self.path)

    def test_explicit_opt_in_is_required(self):
        with self.assertRaisesRegex(ValueError, 'allow-budget-extension'):
            load_extension_source(self.path,80000)
        with self.assertRaisesRegex(ValueError, 'allow-budget-extension'):
            run(self.config,continue_from=self.path)

    def test_last_without_best_is_preserved_and_supported(self):
        before = {p.relative_to(self.root):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        source = load_extension_source(self.path,80000,allow_budget_extension=True)
        self.assertTrue(source['fixed_budget_extension'])
        self.assertIsNone(source['best_checkpoint'])
        self.assertIsNone(source['best_checkpoint_sha256'])
        self.assertEqual(source['checkpoint']['step'],60000)
        self.assertEqual(source['start_lrs'],[1e-5,1e-5])
        after = {p.relative_to(self.root):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before,after)

    def test_opt_in_does_not_accept_incomplete_or_changed_source(self):
        json_write(self.root/'completion.json', {'completed':False,'step':59000,'target_steps':60000})
        with self.assertRaisesRegex(ValueError, 'fully completed'):
            load_extension_source(self.path,80000,allow_budget_extension=True)
        json_write(self.root/'completion.json', {'completed':True,'step':60000,'target_steps':60000})
        json_write(self.root/'stats.json', {'training_keys':['other']})
        with self.assertRaisesRegex(ValueError, 'frozen file differs'):
            load_extension_source(self.path,80000,allow_budget_extension=True)

    def test_extension_still_rejects_training_parameter_changes(self):
        source = load_extension_source(self.path,80000,allow_budget_extension=True)
        config = copy.deepcopy(self.config)
        config.update(steps=80000,lr_schedule={'kind':'constant_checkpoint_lr',
                      'start_step':60000,'start_lrs':[1e-5,1e-5]})
        config['_help']={'steps':'从已完成的60000步 last.pt 延续，累计目标80000步；续训阶段保持checkpoint中的最低学习率，不重启升高。'}
        validate_extension_config(config,source,80000)
        config['learning_rate']=1e-4
        with self.assertRaisesRegex(ValueError, 'only total steps'):
            validate_extension_config(config,source,80000)

    def test_reviewed_interface_pair_does_not_allow_model_or_data_changes(self):
        from training.act.source_compatibility import verify_training_sources, compatible_resume_provenance
        current = copy.deepcopy(self.checkpoint['provenance'])
        previous = copy.deepcopy(current)
        previous['trainer_source_sha256'] = 'c7a901e237e1f60c8059af87e76909877fdc9d41a986b1900a3d3dea03858351'
        verify_training_sources(previous)
        self.assertEqual(compatible_resume_provenance(current,previous),previous)
        wrong = copy.deepcopy(previous); wrong['model_source_sha256']='wrong-network'
        with self.assertRaisesRegex(ValueError, 'Frozen training source changed'):
            verify_training_sources(wrong)
        wrong = copy.deepcopy(current); wrong['config']['steps']=80000
        with self.assertRaisesRegex(ValueError, 'Checkpoint provenance changed'):
            compatible_resume_provenance(wrong,previous)


if __name__ == '__main__':
    unittest.main()
