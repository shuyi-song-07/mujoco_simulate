"""DINOv3 policy updates and ACT/DP checkpoint round-trips, without downloads."""
from dataclasses import asdict
import gc
import unittest

import torch

from training.vision.config import VisionConfig
from training.act.act_model import ACTConfig, ACTPolicy, compute_loss
from training.diffusion.model import DiffusionConfig, DiffusionPolicy
from training.diffusion.train import EMA, DEFAULT_EMA


class DINOv3PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls): torch.set_num_threads(cls.threads)

    def tearDown(self): gc.collect()

    def test_reviewed_resnet_source_addition_preserves_old_checkpoint_identity(self):
        import copy
        from training.act.source_compatibility import (REVIEWED_VISION_ADDITION,
            _source_state, compatible_resume_provenance, verify_training_sources)
        from pathlib import Path
        fields, actual = _source_state(Path(__file__).resolve().parents[2] / 'training/act')
        current = {field: actual[name] for name, field in fields.items()}
        current['model'] = asdict(ACTConfig())
        previous = copy.deepcopy(current)
        previous['model'].pop('vision')
        for name, field in (('act_model.py','model_source_sha256'),('train.py','trainer_source_sha256')):
            previous[field] = REVIEWED_VISION_ADDITION[name]['before']
        self.assertEqual(compatible_resume_provenance(current,previous),previous)
        wrong = copy.deepcopy(previous)
        wrong['model']['vision'] = asdict(VisionConfig())
        with self.assertRaisesRegex(ValueError, 'Frozen training source changed'):
            verify_training_sources(wrong)

    def test_act_update_and_full_checkpoint_restore(self):
        config = ACTConfig(vision=asdict(VisionConfig()), num_cameras=1, hidden_dim=32,
            heads=4, feedforward_dim=64, encoder_layers=1, decoder_layers=1,
            posterior_layers=1, latent_dim=4, dropout=0.)
        model = ACTPolicy(config).train()
        image, state = torch.rand(1,1,3,48,64), torch.rand(1,16)
        actions, padding = torch.rand(1,30,14), torch.zeros(1,30,dtype=torch.bool)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        before = model.image_projection.weight.detach().clone()
        out = model(image, state, actions, padding)
        # Original ACT L1+KL objective; no labels for auxiliary heads.
        losses = compute_loss(out, {'action':actions}, {'action':~padding}, variant='baseline')
        losses['total'].backward(); optimizer.step()
        self.assertFalse(torch.equal(before, model.image_projection.weight))
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        self.assertFalse(model.backbone.encoder.training)
        model.eval()
        with torch.no_grad(): expected = model(image,state)['action']
        restored = ACTPolicy(ACTConfig(**asdict(config)), load_pretrained=False).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad(): actual = restored(image,state)['action']
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_dp_update_ema_and_prediction_restore(self):
        config = DiffusionConfig(vision=asdict(VisionConfig()), image_size=(64,48),
            crop_shape=(42,56), observation_horizon=2, feature_dim=16,
            time_dim=16, down_dims=(16,32), diffusion_steps=8, inference_steps=2)
        model = DiffusionPolicy(config).train()
        ema = EMA(model, DEFAULT_EMA)
        image, state = torch.rand(1,2,1,3,48,64), torch.rand(1,2,16)
        actions = torch.rand(1,30,14)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        before = model.image_projection.weight.detach().clone()
        loss = model.compute_loss(image,state,actions,torch.zeros(1,30,dtype=torch.bool))['loss']
        loss.backward(); optimizer.step(); ema.update(model)
        self.assertFalse(torch.equal(before,model.image_projection.weight))
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        self.assertFalse(model.backbone.encoder.training)
        restored = DiffusionPolicy(DiffusionConfig(**asdict(config)),load_pretrained=False).eval()
        restored.load_state_dict(ema.model.state_dict(),strict=True)
        with torch.no_grad():
            expected = ema.model.predict_action(image,state,generator=torch.Generator().manual_seed(5))
            actual = restored.predict_action(image,state,generator=torch.Generator().manual_seed(5))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)


if __name__ == '__main__': unittest.main()
