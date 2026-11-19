"""Dense feature ordering, padding, frozen gradients and full state restoration."""
from dataclasses import asdict
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from training.vision.config import VisionConfig, validate_vision
from training.vision.dinov3 import DINOv3Backbone


class DINOv3BackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.model = DINOv3Backbone(asdict(VisionConfig()))

    @classmethod
    def tearDownClass(cls):
        del cls.model
        torch.set_num_threads(cls.threads)

    def test_dense_tokens_match_timm_after_explicit_padding_and_normalization(self):
        image = torch.rand(1, 3, 42, 56)
        actual = self.model(image)
        normalized = (F.pad(image, (0, 8, 0, 6), mode='replicate') - self.model.mean) / self.model.std
        with torch.no_grad():
            reference = self.model.encoder.forward_features(normalized)[:, 5:]
        self.assertEqual(actual.shape, (1, 384, 3, 4))
        torch.testing.assert_close(actual.flatten(2).transpose(1, 2), reference, rtol=0, atol=0)

    def test_parent_train_cannot_unfreeze_encoder_and_adapter_can_backpropagate(self):
        adapter = torch.nn.Conv2d(384, 8, 1)
        network = torch.nn.Sequential(self.model, adapter).train()
        self.assertFalse(self.model.encoder.training)
        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
        network(torch.rand(2, 3, 48, 64)).square().mean().backward()
        self.assertTrue(torch.isfinite(adapter.weight.grad).all())
        self.assertGreater(float(adapter.weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_invalid_normalized_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'RGB'):
            self.model(torch.full((1,3,48,64), -1.))

    def test_configuration_cannot_silently_enable_auxiliary_loss_or_other_model(self):
        for values in ({'model_name':'wrong'}, {'frozen':False}, {'frozen':1}):
            with self.assertRaises(ValueError): VisionConfig(**values)
        with self.assertRaises(ValueError): validate_vision({}, 'gesture')

    def test_full_state_restores_without_initial_weight_file_or_download(self):
        with patch('timm.models._hub.download_cached_file', side_effect=AssertionError('network access')):
            restored = DINOv3Backbone(asdict(VisionConfig()), 'missing.safetensors', load_pretrained=False)
            restored.load_state_dict(self.model.state_dict(), strict=True)
        image = torch.rand(1,3,48,64)
        torch.testing.assert_close(self.model(image), restored(image), rtol=0, atol=0)


if __name__ == '__main__': unittest.main()
