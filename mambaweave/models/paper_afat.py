"""Adaptive Frequency-Aware Transformer (MambaWeave, Section 3.2)."""

import torch
from torch import nn
from torch.nn import functional as F


class Wavelet(nn.Module):
    """Channel-specific analysis filters and their tied synthesis operator."""

    def __init__(self, channels):
        super().__init__()
        # LL, LH, HL, HH in the same order as the grouped convolution outputs.
        haar = torch.tensor([
            [[1., 1.], [1., 1.]],
            [[1., -1.], [1., -1.]],
            [[1., 1.], [-1., -1.]],
            [[1., -1.], [-1., 1.]],
        ]) / 2
        filters = F.interpolate(haar[None], size=4, mode="bilinear", align_corners=False)
        self.filters = nn.Parameter(filters.repeat(channels, 1, 1, 1))

    def forward(self, x):
        # Eq. (1). Complete the last pair of samples for odd spatial dimensions.
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2))
        channels = self.filters.size(0)
        bands = F.conv2d(x, self.filters.view(-1, 1, 4, 4), stride=2,
                         padding=1, groups=channels)
        return bands.unflatten(1, (channels, 4)).transpose(1, 2)  # B, 4, C, H', W'

    def inverse(self, bands, size):
        packed = bands.transpose(1, 2).flatten(1, 2)
        x = F.conv_transpose2d(packed, self.filters.view(-1, 1, 4, 4), stride=2,
                               padding=1, groups=self.filters.size(0))
        return x[..., :size[0], :size[1]]

    def orthogonality_loss(self):
        # Eq. (2) sums all 16 squared errors per channel.
        kernels = self.filters.flatten(2)
        gram = kernels @ kernels.transpose(1, 2)
        identity = torch.eye(4, device=gram.device, dtype=gram.dtype)
        return (gram - identity).square().sum((1, 2)).mean()


def _gate(inputs, hidden, outputs, groups=1):
    return nn.Sequential(
        nn.Conv2d(inputs, hidden, 1, groups=groups),
        nn.ReLU(),
        nn.Conv2d(hidden, outputs, 1, groups=groups),
        nn.Sigmoid(),
    )


class BandTransformer(nn.Module):
    """One pre-norm block shared across bands, with independent spatial attention."""

    def __init__(self, channels):
        super().__init__()
        # Keep native C on the residual path and use four 16-wide attention heads.
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * 64)
        self.out = nn.Linear(64, channels)
        self.ffn = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 128),
                                 nn.GELU(), nn.Linear(128, channels))

    def forward(self, bands):
        b, n, c, h, w = bands.shape
        tokens = bands.reshape(b * n, c, h * w).transpose(1, 2)
        qkv = self.qkv(self.norm(tokens)).reshape(b * n, h * w, 3, 4, 16)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v)
        tokens = tokens + self.out(context.transpose(1, 2).flatten(2))
        tokens = tokens + self.ffn(tokens)
        return tokens.transpose(1, 2).reshape(b, n, c, h, w)


class LineRefinement(nn.Module):
    """Directional filtering, artifact suppression and continuity, Eqs. (4)–(7)."""

    def __init__(self, channels, hidden):
        super().__init__()
        c = channels
        self.horizontal = nn.Conv2d(c, c, (1, 7), padding=(0, 3), groups=c)
        self.vertical = nn.Conv2d(c, c, (7, 1), padding=(3, 0), groups=c)
        self.edge = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1, groups=c),
        )
        self.fusion = nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), nn.GroupNorm(1, c))
        self.continuity = _gate(c, hidden, c)

    def forward(self, bands):
        ll, lh, hl, hh = bands.unbind(1)
        lh = self.horizontal(lh)
        hl = self.vertical(hl)
        hh = hh * self.edge(hh).sigmoid()
        fused = self.fusion(torch.cat((lh, hl), dim=1))
        correction = 0.2 * fused * self.continuity(fused)
        return torch.stack((ll, lh + correction, hl + correction, hh), dim=1)


class AFATLevel(nn.Module):
    def __init__(self, channels, reduction, stage):
        super().__init__()
        self.stage = stage
        c = channels
        hidden = max(1, c // reduction)
        self.wavelet = Wavelet(c)
        if stage != "wavelet":
            self.band_gate = _gate(4 * c, 4 * hidden, 4 * c, groups=4)
            self.cross_gate = _gate(4 * c, 4 * hidden, 4 * c)
            self.transformer = BandTransformer(c)
        if stage in ("line", "full"):
            self.refine = LineRefinement(c, hidden)
        if stage == "full":
            self.fusion_gate = _gate(2 * c, hidden, c)

    def forward(self, x):
        size = x.shape[-2:]
        bands = self.wavelet(x)
        aux = {}
        if self.training or self.stage == "wavelet":
            raw = self.wavelet.inverse(bands, size)
        if self.training:
            # Eq. (3) reconstructs the raw bands before any gating or refinement.
            aux["loss_ortho"] = self.wavelet.orthogonality_loss()
            aux["loss_recon"] = F.l1_loss(raw, x)
        if self.stage == "wavelet":
            return raw, aux

        pooled = bands.mean((-2, -1), keepdim=True).flatten(1, 2)
        per_band = self.band_gate(pooled)
        cross = self.cross_gate(pooled * per_band)
        bands = bands * (per_band * cross).unflatten(1, (4, x.size(1)))
        bands = self.transformer(bands)
        if self.stage in ("line", "full"):
            bands = self.refine(bands)
        freq = self.wavelet.inverse(bands, size)
        if self.stage != "full":
            return freq, aux

        # Eq. (8) computes both global descriptors from the frequency branch.
        avg = freq.mean((-2, -1), keepdim=True)
        maximum = freq.amax((-2, -1), keepdim=True)
        gamma = self.fusion_gate(torch.cat((avg, maximum), dim=1))
        return gamma * freq + (1 - gamma) * x, aux


class AFAT(nn.Module):
    """Refine backbone scales at native widths. Auxiliary losses are unweighted.

    The cumulative stages follow Table 3, with the per-band Transformer included
    from the channel gating stage onward.
    """

    def __init__(self, channels, reduction=16, stage="full"):
        super().__init__()
        if stage not in ("wavelet", "channel", "line", "full"):
            raise ValueError(f"Unknown AFAT stage {stage!r}")
        if not channels or reduction < 1:
            raise ValueError("AFAT requires at least one scale and a positive reduction")
        self.levels = nn.ModuleList(AFATLevel(c, reduction, stage) for c in channels)

    def forward(self, features):
        if len(features) != len(self.levels):
            raise ValueError(f"Expected {len(self.levels)} feature scales, got {len(features)}")
        outputs, losses = zip(*(level(x) for level, x in zip(self.levels, features)))
        aux = {name: torch.stack([loss[name] for loss in losses]).mean()
               for name in losses[0]}
        return list(outputs), aux
