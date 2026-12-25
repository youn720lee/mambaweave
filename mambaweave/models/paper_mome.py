"""MambaWeave §3.3. Inputs follow LINEA's decoder layout, with queries sorted
by decreasing encoder score. No length labels or length thresholds are used.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .attention_mechanism import ms_deform_attn_core_pytorchv2
from .linea_utils import get_activation

try:
    # The Python package can also be installed without the Mamba-1 kernel.
    import selective_scan_cuda  # noqa: F401
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    selective_scan_fn = None


def _affine_scan(a, b):
    """Inclusive h[t] = a[t] * h[t-1] + b[t] along axis 1, with h[-1] = 0.

    Compose adjacent pairs, scan the pairs, then recover the even states.
    This takes linear work, logarithmic depth, and no divisions by products
    of small decay rates. The same autograd path works on CPU and GPU.
    """
    if b.size(1) <= 1:
        return b
    pairs = b.size(1) // 2
    left, right = slice(0, 2 * pairs, 2), slice(1, None, 2)
    odd = _affine_scan(a[:, right] * a[:, left], a[:, right] * b[:, left] + b[:, right])
    even = torch.cat((b[:, :1], a[:, 2::2] * odd[:, : (b.size(1) - 1) // 2] + b[:, 2::2]), 1)
    joined = torch.stack((even[:, :pairs], odd), dim=2).flatten(1, 2)
    return torch.cat((joined, even[:, pairs:]), 1) if b.size(1) % 2 else joined


class MambaScan(nn.Module):
    """One causal Mamba-1 direction. Inputs and outputs are [batch, queries, d]."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        inner = expand * d_model
        rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, d_conv, padding=d_conv - 1, groups=inner)
        self.x_proj = nn.Linear(inner, rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(rank, inner)
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, d_model, bias=False)
        # Log-uniform initial time steps in [1e-3, 1e-1] after softplus.
        with torch.no_grad():
            self.dt_proj.weight.uniform_(-rank**-0.5, rank**-0.5)
            dt = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.dt_proj.bias.copy_(dt.expm1().log())

    def forward(self, x):
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :x.size(1)]).transpose(1, 2)
        state_size = self.A_log.size(1)
        dt, b, c = self.x_proj(u).split((self.dt_proj.in_features, state_size, state_size), -1)
        dt = self.dt_proj(dt)
        a = -self.A_log.float().exp()
        if selective_scan_fn is not None and u.is_cuda:
            y = selective_scan_fn(
                u.transpose(1, 2), dt.transpose(1, 2), a, b.transpose(1, 2), c.transpose(1, 2),
                self.D.float(), z.transpose(1, 2), delta_softplus=True,
            ).transpose(1, 2)
        else:
            # Accumulate in float32 even when the projections run under AMP.
            dt = F.softplus(dt.float())
            decay = (dt.unsqueeze(-1) * a).exp()
            drive = (dt * u.float()).unsqueeze(-1) * b.float().unsqueeze(2)
            states = _affine_scan(decay, drive)
            y = (states * c.float().unsqueeze(2)).sum(-1) + u.float() * self.D.float()
            y = (y * F.silu(z.float())).to(u.dtype)
        return self.out_proj(y)


class BidirectionalMamba(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.forward_scan = MambaScan(d_model)
        self.reverse_scan = MambaScan(d_model)

    def _mix(self, x):
        return self.forward_scan(x) + self.reverse_scan(x.flip(1)).flip(1)

    def forward(self, x, mask=None):
        if mask is None:
            return self._mix(x)
        # A LINEA denoising mask can be asymmetric. Reset the state for each
        # visibility pattern so the reverse scan cannot leak masked queries.
        if mask.diagonal().any():
            raise ValueError("Mamba requires each query to see itself")
        result = torch.zeros_like(x)
        patterns, groups = torch.unique(mask, dim=0, return_inverse=True)
        for group, blocked in enumerate(patterns):
            visible = (~blocked).nonzero(as_tuple=True)[0]
            mixed = self._mix(x[:, visible])
            keep = groups[visible] == group
            result[:, visible[keep]] = mixed[:, keep].to(result.dtype)
        return result


class DeformableLineAttention(nn.Module):
    """Equations (12)–(13), shared between the experts within a decoder layer."""

    def __init__(self, d_model, n_heads, n_levels, n_points):
        super().__init__()
        points = [n_points] * n_levels if isinstance(n_points, int) else list(n_points)
        if len(points) != n_levels or min(points) < 1 or d_model % n_heads:
            raise ValueError("Expected one positive sample count per level and d_model divisible by n_heads")
        self.n_heads = n_heads
        self.points = points
        count = n_heads * sum(points)
        self.sampling_ratios = nn.Linear(d_model, count)
        self.sampling_offsets = nn.Linear(d_model, 2 * count)
        self.attention_weights = nn.Linear(d_model, count)
        # Sample the centers of equal intervals within each level initially.
        with torch.no_grad():
            ratios = torch.cat([(torch.arange(k) + 0.5) / k for k in points])
            self.sampling_ratios.weight.zero_()
            self.sampling_ratios.bias.copy_(ratios.logit().repeat(n_heads))
            self.sampling_offsets.weight.zero_()
            self.sampling_offsets.bias.zero_()
            self.attention_weights.weight.zero_()
            self.attention_weights.bias.zero_()

    def forward(self, query, endpoints, memory, spatial_shapes):
        shape = (*query.shape[:2], self.n_heads, sum(self.points))
        ratios = self.sampling_ratios(query).reshape(*shape, 1).sigmoid()
        start, end = endpoints[:, :, None, None].chunk(2, -1)
        base = (1 - ratios) * start + ratios * end
        # Predict offsets in feature pixels, convert to normalized (x, y).
        sizes = query.new_tensor([(w, h) for (h, w), n in zip(spatial_shapes, self.points)
                                  for _ in range(n)])
        locations = base + self.sampling_offsets(query).reshape(*shape, 2) / sizes
        weights = self.attention_weights(query).reshape(shape).softmax(-1)
        return ms_deform_attn_core_pytorchv2(
            memory, spatial_shapes, locations.to(memory[0].dtype), weights, self.points
        )


class _Expert(nn.Module):
    def __init__(self, kind, d_model, n_heads, d_ffn, dropout, activation):
        super().__init__()
        self.interaction = (
            BidirectionalMamba(d_model) if kind == "mamba"
            else nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn), get_activation(activation), nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
        )

    def forward(self, q, pos, endpoints, memory, shapes, cross_attn, mask):
        if isinstance(self.interaction, BidirectionalMamba):
            mixed = self.interaction(q + pos, mask)
        else:
            key = q + pos
            mixed = self.interaction(key, key, q, attn_mask=mask, need_weights=False)[0]
        q = self.norm1(q + self.dropout(mixed))
        context = cross_attn(q + pos, endpoints, memory, shapes)
        q = self.norm2(q + self.dropout(context))
        return self.norm3(q + self.dropout(self.ffn(q)))


class MoMELayer(nn.Module):
    """Algorithm 1. Each expert receives only its assigned queries per image.

    Returns updated queries [N,B,d], unweighted balance loss, and soft gates
    [B,N,2]. Single-expert ablations have zero balance loss and no gates.
    """

    def __init__(self, d_model=256, n_head=8, dim_feedforward=512, dropout=0.,
                 activation="relu", n_levels=3, n_points=(4, 1, 1), mode="mome"):
        super().__init__()
        kinds = {
            "mome": ("transformer", "mamba"),
            "moe": ("transformer", "transformer"),
            "mamba": ("mamba",),
            "transformer": ("transformer",),
        }
        if mode not in kinds:
            raise ValueError(f"Unknown decoder mode {mode!r}")
        self.cross_attn = DeformableLineAttention(d_model, n_head, n_levels, n_points)
        self.experts = nn.ModuleList(
            _Expert(kind, d_model, n_head, dim_feedforward, dropout, activation)
            for kind in kinds[mode]
        )
        self.gate = None
        if len(self.experts) == 2:
            self.gate = nn.Sequential(
                nn.Linear(d_model + 4, d_model // 2, bias=False), nn.ReLU(),
                nn.Linear(d_model // 2, 2, bias=False),
            )

    def forward(self, tgt, tgt_query_pos=None, tgt_query_sine_embed=None,
                tgt_key_padding_mask=None, tgt_reference_points=None, memory=None,
                memory_spatial_shapes=None, memory_pos=None, self_attn_mask=None,
                cross_attn_mask=None):
        if cross_attn_mask is not None:
            raise ValueError("LINEA line sampling does not support a dense cross-attention mask")
        if self_attn_mask is not None and (self_attn_mask.ndim != 2 or self_attn_mask.dtype != torch.bool):
            raise ValueError("Expected a boolean [N,N] LINEA self-attention mask")
        q = tgt.transpose(0, 1)
        p = tgt_reference_points.squeeze(2).transpose(0, 1).to(q.dtype)
        pos = torch.zeros_like(q) if tgt_query_pos is None else tgt_query_pos.transpose(0, 1)
        valid = torch.ones(q.shape[:2], dtype=torch.bool, device=q.device)
        if tgt_key_padding_mask is not None:
            valid = ~tgt_key_padding_mask

        soft = None
        balance = q.new_zeros(())
        if self.gate is not None:
            # (9)–(10). Only the chosen component is needed after dispatch.
            logits = self.gate(torch.cat((q, p), dim=-1))
            soft = logits.float().softmax(-1)
            chosen = soft.argmax(-1)
            hard = F.one_hot(chosen, num_classes=2).to(soft.dtype)
            ste = (hard - soft).detach() + soft
            if self.training:
                # (11) KL(mean_i g_i || uniform), then average over images.
                mean = (soft * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
                balance = (mean * (mean.clamp_min(1e-30).log() + math.log(2))).sum(-1).mean()

        result = torch.zeros_like(q)
        heads = self.cross_attn.n_heads
        for batch in range(q.size(0)):
            image_memory = [m[batch * heads:(batch + 1) * heads] for m in memory]
            for k, expert in enumerate(self.experts):
                selected = valid[batch] if soft is None else valid[batch] & (chosen[batch] == k)
                # nonzero preserves the encoder-confidence order for both scans.
                indices = selected.nonzero(as_tuple=True)[0]
                if not indices.numel():
                    continue
                mask = None
                if self_attn_mask is not None:
                    mask = self_attn_mask[indices[:, None], indices[None, :]]
                out = expert(
                    q[batch, indices][None], pos[batch, indices][None], p[batch, indices][None],
                    image_memory, memory_spatial_shapes, self.cross_attn, mask,
                )[0]
                if soft is not None:
                    # Algorithm 1 line 10, with the zero entries omitted.
                    out = out * ste[batch, indices, k, None].to(out.dtype)
                result[batch, indices] = out.to(q.dtype)
        return result.transpose(0, 1), balance, soft
