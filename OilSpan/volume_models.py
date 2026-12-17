"""Five-section input adapters, volume estimators and counts. No OilSpan predictions are used."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import label
from graph import distance


def signed(oil):
    return np.round(np.clip(4.0 * (distance(oil) - distance(~oil)), -127, 127)).astype(np.int8)


def conv(x, y):
    return nn.Sequential(
        nn.Conv3d(x, y, 3, padding=1, bias=False),
        nn.BatchNorm3d(y),
        nn.SiLU(),
        nn.Conv3d(y, y, 3, padding=1, bias=False),
        nn.BatchNorm3d(y),
        nn.SiLU(),
    )


class StackNet(nn.Module):
    def __init__(self, h=16, extra=0):
        super().__init__()
        self.d0 = conv(8 + extra, h)
        self.d1 = conv(h, 2 * h)
        self.d2 = conv(2 * h, 4 * h)
        self.d3 = conv(4 * h, 6 * h)
        self.u2 = conv(10 * h, 4 * h)
        self.u1 = conv(6 * h, 2 * h)
        self.u0 = conv(3 * h, h)
        self.head = nn.Conv3d(h, 1, 1)

    def forward(self, q):
        def down(x):
            return F.max_pool3d(x, 2)

        def join(a, b):
            y = F.interpolate(a, size=b.shape[2:], mode="trilinear", align_corners=False)
            return torch.cat([b, y], dim=1).contiguous(memory_format=torch.channels_last_3d)

        d = self.d0(q)
        e = self.d1(down(d))
        f = self.d2(down(e))
        g = self.d3(down(f))
        a = self.u2(join(g, f))
        b = self.u1(join(a, e))
        return self.head(self.u0(join(b, d))).float()[:, 0] + 6.0 * q[:, 4]


def conditioned(a, s):
    """Inputs B by L by H by W in quarter-pixel signed units."""
    n = (a.shape[1] - 1) * s + 1
    z = torch.arange(n, device=a.device)
    j = (z // s).clamp_max(a.shape[1] - 2)
    t = ((z - j * s) / s)[None, :, None, None]
    left = a[:, j].float()
    right = a[:, j + 1].float()

    def sig(u):
        return torch.tanh(u / (4.0 * s))

    base = sig(torch.lerp(left, right, t))
    return torch.stack(
        [
            (left > 0).float(),
            (right > 0).float(),
            sig(left),
            sig(right),
            base,
            t.expand_as(base),
            ((t == 0) | (t == 1)).float().expand_as(base),
            torch.full_like(base, s / 16.0),
        ],
        -1,
    ).permute(0, 4, 1, 2, 3)


def channels(img, s, device):
    # B,n,h,w of measured codes. The binary input, plus ten channels of marks.
    field = np.stack([np.stack([signed(t >= 3) for t in v]) for v in img])
    f = conditioned(torch.as_tensor(field, device=device), s)
    P = torch.as_tensor(np.ascontiguousarray(img), device=device)
    m = ((torch.arange(f.size(2), device=device)) // s).clamp_max(P.size(1) - 2)
    return torch.cat(
        [f] + [(P[:, m + i] == v)[:, None] for i in [0, 1] for v in range(3, 8)], 1
    ).contiguous(memory_format=torch.channels_last_3d)


class MarkNet(StackNet):
    def __init__(self, h=16):
        super().__init__(h, 10)
        self.head = nn.Conv3d(h, 6, 1)

    def forward(self, q):
        def join(t, side):
            y = F.interpolate(t, size=side.shape[2:], mode="trilinear", align_corners=False)
            return torch.cat([side, y], dim=1).contiguous(memory_format=torch.channels_last_3d)

        a = self.d0(q)
        b = self.d1(F.max_pool3d(a, 2))
        c = self.d2(F.max_pool3d(b, 2))
        d = self.d3(F.max_pool3d(c, 2))
        y = self.u2(join(d, c))
        y = self.u1(join(y, b))
        y = self.head(self.u0(join(y, a))).float()
        return y[:, 0] + 6.0 * q[:, 4], y[:, 1:]


class Residual(nn.Module):
    def __init__(self):
        from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet

        super().__init__()
        self.net = ResidualEncoderUNet(
            input_channels=18,
            n_stages=4,
            features_per_stage=[16, 32, 64, 96],
            conv_op=nn.Conv3d,
            kernel_sizes=[3] * 4,
            strides=[1, 2, 2, 2],
            n_blocks_per_stage=[1, 2, 3, 3],
            num_classes=6,
            n_conv_per_stage_decoder=[1, 1, 1],
            conv_bias=True,
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs=dict(eps=1.0e-5, affine=True),
            nonlin=nn.LeakyReLU,
            nonlin_kwargs=dict(negative_slope=0.01, inplace=True),
            deep_supervision=False,
        )
        self.net.apply(ResidualEncoderUNet.initialize)

    def forward(self, x):
        d, h, w = x.shape[2:]
        v = F.pad(x, [0, -w % 8, 0, -h % 8, 0, -d % 8], mode="replicate").contiguous(
            memory_format=torch.channels_last_3d
        )
        y = self.net(v)[:, :, :d, :h, :w].float()
        return y[:, 0] + 6 * x[:, 4], y[:, 1:]


@torch.inference_mode()
def predict(nets, img, s, device, fp32=False):
    occ = None
    w = 0
    for flip in [False, True]:
        u = img[::-1] if flip else img
        q = channels(u[None], s, device)
        with torch.autocast(
            device_type=device, dtype=torch.bfloat16, enabled=device == "cuda" and not fp32
        ):
            for net in nets:
                oil, cls = net(q)
                a = oil[0].sigmoid()
                b = cls[0].softmax(0) * a
                if flip:
                    a = a.flip(0)
                    b = b.flip(1)
                if occ is None:
                    occ = a.clone()
                    mass = b.clone()
                else:
                    occ += a
                    mass += b
                w += 1
                del oil, cls, a, b
        del q
    c = (mass / occ.clamp_min(1e-18)).cpu().numpy()
    x = np.rint((255.0 / w) * occ.cpu().numpy()).clip(1, 254).astype("u1")
    x[::s] = (img >= 3) * 255
    for k in range(5):
        c[k, ::s] = img == k + 3
    return x, c


def counts(img, s, prob, cls, levels):
    # Keep every body, including those not touching a measured section.
    data = []
    for level in levels:
        mask = prob >= level
        c, n = label(mask)
        tag = c[::s]
        assert np.array_equal(tag > 0, img >= 3)
        measured = tag[tag > 0] - 1
        mask[::s] = False
        hidden = c[mask] - 1
        z = np.zeros((n, 10))
        for k, v in enumerate(cls):
            z[:, k] = np.bincount(measured, weights=v[::s][tag > 0], minlength=n)
            z[:, k + 5] = np.bincount(hidden, weights=v[mask], minlength=n)
        assert np.abs(z.sum() - (c > 0).sum()) < 0.05 + (c > 0).sum() * 2.0e-6
        data.append(z)
    f = np.asarray([np.count_nonzero(label_img >= 3) for label_img in img])
    tally = np.stack([np.bincount(a.ravel(), minlength=8)[3:8] for a in img]).astype(float)
    assert (f == tally.sum(1)).all()
    tally[[0, -1]] *= 0.5
    census = tally.sum(0) * (s - 1)
    n = sum(label(a >= 3)[1] for a in img)
    return n, census, data
