"""A three-level U-Net trained from random initialization on 128x128 maps.

The public train/predict interface accepts uint8 NHWC chips at 512x512.
TrainingSet allows multiple independent fits to reuse the reduced inputs.
Nothing in this module reads files, downloads weights, or selects a split.
"""
import math
import operator
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SIDE = 128
PIXELS = SIDE * SIDE
IGNORE = 255


def _integer(name, x, lo, hi=None):
    if isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    n = operator.index(x)
    if n < lo or (hi is not None and n > hi):
        raise ValueError(f"{name} out of range")
    return n


def _check_images(x):
    if not isinstance(x, np.ndarray) or x.dtype != np.uint8:
        raise TypeError("X must be a uint8 numpy array")
    if x.ndim != 4 or x.shape[1:] != (512, 512, 3):
        raise ValueError("expected X with shape (n,512,512,3)")


def _tensor(a, device):
    if not a.flags.c_contiguous or not a.flags.writeable or any(s < 0 for s in a.strides):
        a = a.copy(order="C")
    return torch.from_numpy(a).to(device=device)


def _reduce(x, device):
    """4x4 area mean with no interpolation across cells. Output is NHWC."""
    z = _tensor(x, device).permute(0, 3, 1, 2).float()
    z = F.avg_pool2d(z, kernel_size=4, stride=4)
    return z.mul_(1.0 / 127.5).sub_(1.0).permute(0, 2, 3, 1)


def _conv_pair(before, after):
    layers = []
    for channels in (before, after):
        layers.extend((
            nn.Conv2d(channels, after, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, after // 4), after),
            nn.ReLU(inplace=True),
        ))
    return nn.Sequential(*layers)


class _Up(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(2 * channels, channels, 2, stride=2, bias=False)
        self.mix = _conv_pair(2 * channels, channels)

    def forward(self, x, skip):
        return self.mix(torch.cat((self.up(x), skip), dim=1))


class SmallUNet(nn.Module):
    """NCHW normalized RGB input and unnormalized class logits on the same grid."""

    def __init__(self, classes):
        super().__init__()
        self.classes = _integer("classes", classes, 2, 255)
        self.enc1 = _conv_pair(3, 16)
        self.enc2 = _conv_pair(16, 32)
        self.enc3 = _conv_pair(32, 64)
        self.center = _conv_pair(64, 128)
        self.dec3 = _Up(64)
        self.dec2 = _Up(32)
        self.dec1 = _Up(16)
        self.head = nn.Conv2d(16, self.classes, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        u = self.center(F.max_pool2d(c, 2))
        u = self.dec3(u, c)
        u = self.dec2(u, b)
        return self.head(self.dec1(u, a))


def _cudnn(device):
    if device.type == "cuda":
        return torch.backends.cudnn.flags(
            enabled=True, benchmark=False, deterministic=True, allow_tf32=False)
    return nullcontext()


def _permutations(device):
    p = torch.arange(PIXELS, device=device).view(SIDE, SIDE)
    return torch.stack((p, p.flip(0), p.flip(1), p.flip((0, 1)))).reshape(4, PIXELS)


class TrainingSet:
    """Cache only the supplied training split on one device, with no model state."""

    @torch.no_grad()
    def __init__(self, X, Y, classes, batch=16, device="cuda"):
        _check_images(X)
        self.classes = _integer("classes", classes, 2, 255)
        batch = _integer("batch", batch, 1)
        if not isinstance(Y, np.ndarray) or Y.dtype != np.uint8:
            raise TypeError("Y must be a uint8 numpy array")
        if Y.shape != (len(X), SIDE, SIDE):
            raise ValueError("expected Y with shape (n,128,128)")
        counts = np.zeros(256, dtype=np.int64)
        valid = np.zeros(len(X), dtype=bool)
        for start in range(0, len(X), batch):
            y = Y[start:start + batch]
            counts += np.bincount(y.ravel(), minlength=256)
            valid[start:start + len(y)] = (y != IGNORE).any(axis=(1, 2))
        if counts[self.classes:IGNORE].any():
            raise ValueError("Y contains a label outside [0, classes) other than 255")
        self.indices = np.flatnonzero(valid)
        if self.indices.size == 0:
            raise ValueError("training requires at least one labeled pixel")
        c = counts[:self.classes]
        weights = np.minimum(5.0, np.sqrt(c.max() / np.maximum(c, 1)))
        weights[c == 0] = 0
        dev = torch.device(device)
        if dev.type not in ("cpu", "cuda"):
            raise ValueError("expected a CPU or CUDA device")
        self.weights = torch.as_tensor(weights, dtype=torch.float32, device=dev)
        self.device = self.weights.device
        self.use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        self.flips = _permutations(self.device)
        # Copy on CPU too, so reusing the cache never aliases caller-owned arrays.
        self.labels = _tensor(Y, self.device).reshape(-1)
        if dev.type == "cpu":
            self.labels = self.labels.clone()
        rgb = torch.empty((len(X), SIDE, SIDE, 3), dtype=torch.float32, device=self.device)
        for start in range(0, len(X), batch):
            rgb[start:start + batch].copy_(_reduce(X[start:start + batch], self.device))
        self.rgb = rgb.view(-1, 3)

    def _batch(self, plan):
        # Use identical flat indices for imagery and labels, including ignored cells.
        pos = (self.flips.index_select(0, plan[:, 1]) +
               plan[:, 0, None] * PIXELS).reshape(-1)
        x = self.rgb.index_select(0, pos).view(-1, SIDE, SIDE, 3)
        y = self.labels.index_select(0, pos).view(-1, SIDE, SIDE)
        return x.permute(0, 3, 1, 2), y.long()

    def train(self, seed, epochs=16, batch=16):
        """Fresh CPU-seeded weights, optimizer, schedule and augmentation stream."""
        seed = _integer("seed", seed, 0, 2**63 - 1)
        epochs = _integer("epochs", epochs, 1)
        batch = _integer("batch", batch, 1)
        rng = np.random.default_rng(seed)
        # Parameter initialization is the only torch RNG consumer.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = SmallUNet(self.classes)
        model.to(device=self.device, memory_format=torch.channels_last)
        model.train()
        cuda = self.device.type == "cuda"
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4, fused=cuda)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0002)
        curve = []
        n = len(self.indices)
        with _cudnn(self.device):
            for _ in range(epochs):
                # One transfer per epoch. No host reads of batch losses.
                plan = np.stack((rng.permutation(self.indices), rng.integers(4, size=n)), axis=1)
                plan = torch.as_tensor(plan, device=self.device, dtype=torch.long)
                total = torch.zeros((), device=self.device)
                for rows in plan.split(batch):
                    x, y = self._batch(rows)
                    opt.zero_grad(set_to_none=True)
                    amp = (torch.autocast("cuda", dtype=torch.bfloat16)
                           if self.use_bf16 else nullcontext())
                    with amp:
                        logits = model(x)
                    loss = F.cross_entropy(logits.float(), y, weight=self.weights,
                                           ignore_index=IGNORE)
                    loss.backward()
                    opt.step()
                    total.add_(loss.detach(), alpha=len(rows))
                schedule.step()
                epoch_loss = float(total / n)
                if not math.isfinite(epoch_loss):
                    raise FloatingPointError("non-finite training loss")
                curve.append(epoch_loss)
        opt.zero_grad(set_to_none=True)
        return model.eval(), curve


def train(X, Y, classes, seed, epochs=16, batch=16, device="cuda"):
    """Fit all weights from scratch, returning an evaluation model and epoch losses."""
    return TrainingSet(X, Y, classes, batch, device).train(seed, epochs, batch)


@torch.inference_mode()
def predict(model, X, batch=16):
    """Use FP32 evaluation, no augmentation and no access to reference labels."""
    _check_images(X)
    batch = _integer("batch", batch, 1)
    dev = next(model.parameters()).device
    output = torch.empty((len(X), SIDE, SIDE), device=dev, dtype=torch.uint8)
    finite = torch.ones((), device=dev, dtype=torch.bool)
    old_mode = model.training
    model.eval()
    try:
        with _cudnn(dev):
            for start in range(0, len(X), batch):
                x = _reduce(X[start:start + batch], dev).permute(0, 3, 1, 2)
                scores = model(x)
                finite.logical_and_(torch.isfinite(scores).all())
                output[start:start + batch].copy_(scores.argmax(1))
        if not bool(finite):
            raise FloatingPointError("non-finite prediction")
        return output.cpu().numpy()
    finally:
        model.train(old_mode)
