"""Synthetic CPU checks for the from-scratch segmentation model."""
import math
import unittest
from unittest.mock import patch

import numpy as np
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("U-Net CPU checks require a local PyTorch installation") from exc

from src import small_unet as unet


def fixture():
    row, col = np.indices((128, 128))
    targets = np.stack((row < 56, col >= 71, row + col > 124)).astype(np.uint8)
    palette = np.array([[225, 17, 47], [23, 233, 19]], dtype=np.uint8)
    images = palette[targets].repeat(4, axis=1).repeat(4, axis=2)
    return images, targets


def same_state(test, a, b):
    test.assertEqual(list(a.state_dict()), list(b.state_dict()))
    for key, value in a.state_dict().items():
        test.assertTrue(torch.equal(value, b.state_dict()[key]), key)


class TestSmallUNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_area_mean_and_input_ownership(self):
        rng = np.random.default_rng(128)
        x = rng.integers(256, size=(2, 512, 512, 3), dtype=np.uint8)[:, ::-1]
        y = rng.integers(3, size=(2, 128, 128), dtype=np.uint8)[:, :, ::-1]
        x.flags.writeable = False
        y.flags.writeable = False
        cache = unet.TrainingSet(x, y, 3, batch=1, device="cpu")
        ref = x.reshape(2, 128, 4, 128, 4, 3).mean((2, 4)) / 127.5 - 1.0
        np.testing.assert_allclose(cache.rgb.numpy(), ref.reshape(-1, 3), atol=2e-7)
        np.testing.assert_array_equal(cache.labels.numpy(), y.ravel())
        self.assertFalse(cache.use_bf16)
        x, y = fixture()
        # Negative strides on singleton axes can still be marked C-contiguous.
        single = unet.TrainingSet(x[:1][::-1], y[:1][::-1], 2, device="cpu")
        np.testing.assert_array_equal(single.labels.numpy(), y[0].ravel())
        c = unet.TrainingSet(x, y, 2, device="cpu")
        x.fill(0)
        y.fill(255)
        self.assertGreater(float(c.rgb.max()), 0.0)
        self.assertFalse((c.labels == 255).any())

    def test_four_joint_transforms_and_mask(self):
        x, y = fixture()
        y[2, :9, 50:74] = 255
        cache = unet.TrainingSet(x, y, 2, device="cpu")
        xb, yb = cache._batch(torch.tensor([[2, 0], [2, 1], [2, 2], [2, 3]]))
        for i, axes in enumerate(((), (0,), (1,), (0, 1))):
            ref = np.flip(y[2], axis=axes)
            np.testing.assert_array_equal(yb[i].numpy(), ref)
            estimate = (xb[i, 1] > xb[i, 0]).numpy()
            np.testing.assert_array_equal(estimate[ref != 255], ref[ref != 255])

    def test_geometry_and_trainable_paths(self):
        model = unet.SmallUNet(5)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 482693)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        shapes = []
        for layer in (model.enc1, model.enc2, model.enc3, model.center,
                      model.dec3, model.dec2, model.dec1):
            layer.register_forward_hook(lambda m, a, b: shapes.append(tuple(b.shape[1:])))
        y = model(torch.linspace(-1., 1., 3*128*128).reshape(1, 3, 128, 128))
        self.assertEqual(tuple(y.shape), (1, 5, 128, 128))
        self.assertEqual(shapes, [(16, 128, 128), (32, 64, 64), (64, 32, 32), (128, 16, 16),
                                  (64, 32, 32), (32, 64, 64), (16, 128, 128)])
        y.square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(float(p.grad.abs().sum()), 0., name)

    def test_cpu_seed_cache_and_loss(self):
        x, y = fixture()
        x_before, y_before = x.copy(), y.copy()
        rng = torch.get_rng_state().clone()
        model, curve = unet.train(x, y, 2, seed=1234, epochs=3, batch=2, device="cpu")
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        np.testing.assert_array_equal(x, x_before)
        np.testing.assert_array_equal(y, y_before)
        cache = unet.TrainingSet(x, y, 2, batch=1, device="cpu")
        a, other = cache.train(1234, epochs=3, batch=2)
        same_state(self, model, a)
        self.assertEqual(curve, other)
        self.assertEqual(len(curve), 3)
        self.assertTrue(all(math.isfinite(v) for v in curve))
        self.assertLess(curve[-1], curve[0])
        self.assertFalse(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        different, _ = cache.train(1235, epochs=3, batch=2)
        self.assertFalse(torch.equal(model.enc1[0].weight, different.enc1[0].weight))
        pred = unet.predict(model, x, batch=2)
        self.assertEqual(pred.shape, y.shape)
        self.assertEqual(pred.dtype, np.uint8)
        self.assertLess(int(pred.max()), 2)
        self.assertGreater(float((pred == y).mean()), .9)

    def test_ignore_weight_loss_and_empty_chip(self):
        x, y = fixture()
        y[0].fill(255)
        y[1].fill(0)
        y[2].fill(255)
        y[2, 0, :2] = 1
        cache = unet.TrainingSet(x, y, 3, device="cpu")
        np.testing.assert_array_equal(cache.indices, [1, 2])
        np.testing.assert_array_equal(cache.weights.numpy(), [1., 5., 0.])
        direct = unet.F.cross_entropy
        checked = []

        def verify(logits, truth, **kwargs):
            loss = direct(logits, truth, **kwargs)
            keep = truth != 255
            lab = truth[keep]
            weights = torch.tensor([1., 5., 0.])[lab]
            scores = logits.permute(0, 2, 3, 1)[keep]
            nll = -torch.log_softmax(scores, dim=1).gather(1, lab[:, None]).squeeze(1)
            expected = (nll * weights).sum() / weights.sum()
            self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=5)
            checked.append(int(keep.sum()))
            return loss

        with patch.object(unet.F, "cross_entropy", side_effect=verify):
            m, losses = cache.train(91, epochs=1, batch=2)
        self.assertEqual(checked, [128 * 128 + 2])
        self.assertTrue(math.isfinite(losses[0]))
        self.assertFalse(m.training)

    def test_predict_empty_ties_modes_and_nonfinite(self):
        x, _ = fixture()
        m = unet.SmallUNet(3)
        with torch.no_grad():
            m.head.weight.zero_()
            m.head.bias.zero_()
        self.assertTrue(m.training)
        self.assertEqual(unet.predict(m, x[:0]).shape, (0, 128, 128))
        self.assertFalse(unet.predict(m, x, batch=2).any())
        self.assertTrue(m.training)
        with torch.no_grad():
            m.head.bias[1] = float("nan")
        with self.assertRaises(FloatingPointError):
            unet.predict(m, x[:1])
        self.assertTrue(m.training)

    def test_invalid_inputs(self):
        x, y = fixture()
        for bad in [x[:, :-1], x[0], x[:, :, :, :2]]:
            with self.assertRaises(ValueError):
                unet.TrainingSet(bad, y, 2, device="cpu")
        for labels in [y[:1], np.full_like(y, 2), np.full_like(y, 255)]:
            with self.assertRaises(ValueError):
                unet.TrainingSet(x, labels, 2, device="cpu")
        for xx, yy in [(x.astype(np.float32), y), (x, y.astype(np.int32))]:
            with self.assertRaises(TypeError):
                unet.TrainingSet(xx, yy, 2, device="cpu")
        for bad in [1, 256]:
            with self.assertRaises(ValueError):
                unet.SmallUNet(bad)
        cache = unet.TrainingSet(x, y, 2, device="cpu")
        for opts in [dict(seed=-1), dict(seed=3, batch=0), dict(seed=3, epochs=0)]:
            with self.assertRaises(ValueError):
                cache.train(**opts)
        with self.assertRaises(TypeError):
            cache.train(seed=True)


if __name__ == "__main__":
    unittest.main()
