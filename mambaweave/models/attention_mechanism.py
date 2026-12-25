# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
import torch
import torch.nn.functional as F

from torch import nn
from torch.nn.init import constant_


def ms_deform_attn_core_pytorchv2(value, value_spatial_shapes, sampling_locations, attention_weights, num_points_list):
    """Sample features by scale and aggregate each head with its attention weights."""
    _, D_, _ = value[0].shape
    N_, Lq_, M_, _, _ = sampling_locations.shape

    sampling_grids = 2 * sampling_locations - 1
    sampling_grids = sampling_grids.permute(0, 2, 1, 3, 4).flatten(0, 1)
    sampling_locations_list = sampling_grids.split(num_points_list, dim=-2)

    sampling_value_list = []
    for lid_, (H_, W_) in enumerate(value_spatial_shapes):
        # N_* M_, D_, H_*W_ -> N_*M_, D_, H_, W_
        value_l_ = value[lid_].unflatten(2, (H_, W_))
        # N_*M_, Lq_, P_, 2
        sampling_grid_l_ = sampling_locations_list[lid_]
        # N_*M_, D_, Lq_, P_
        sampling_value_l_ = F.grid_sample(value_l_, sampling_grid_l_,
                                          mode='bilinear', padding_mode='zeros', align_corners=False)
        sampling_value_list.append(sampling_value_l_)
    # (N_, Lq_, M_, L_, P_) -> (N_, M_, Lq_, L_, P_) -> (N_, M_, 1, Lq_, L_*P_)
    attention_weights = attention_weights.transpose(1, 2).reshape(N_*M_, 1, Lq_, sum(num_points_list))
    output = (torch.cat(sampling_value_list, dim=-1) * attention_weights).sum(-1).view(N_, M_*D_, Lq_)
    return output.transpose(1, 2).contiguous()


class MSDeformLineAttn(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_levels=4,
        n_heads=8,
        n_points=4
        ):
        """
        This version is inspired from DFine. We removed the following layers:
        -   value_proj
        -   output_proj
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads, but got {} and {}'.format(d_model, n_heads))

        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads

        num_points_list = [n_points] * n_levels if isinstance(n_points, int) else list(n_points)
        if len(num_points_list) != n_levels or min(num_points_list) < 1:
            raise ValueError("Expected a positive sample count for each feature level")
        self.num_points_list = num_points_list
        self.total_num_points = sum(num_points_list)

        num_points_scale = [1/n for n in num_points_list for _ in range(n)]
        self.register_buffer('num_points_scale', torch.tensor(num_points_scale, dtype=torch.float32).reshape(-1, 1))

        self.sampling_ratios = nn.Linear(d_model, n_heads * sum(num_points_list))
        self.attention_weights = nn.Linear(d_model, n_heads * sum(num_points_list))

        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_ratios.weight.data, 0.)
        with torch.no_grad():
            self.sampling_ratios.bias = nn.Parameter(torch.linspace(-1, 1, self.n_heads * self.total_num_points))

        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)

    def forward(self, query, reference_points, value, value_spatial_shapes):
        """Sample parallel to the predicted segment between normalized endpoints."""
        N, Len_q, _ = query.shape

        sampling_ratios = self.sampling_ratios(query).view(N, Len_q, self.n_heads, self.total_num_points, 1)
        attention_weights = self.attention_weights(query).view(N, Len_q, self.n_heads, self.total_num_points)
        attention_weights = F.softmax(attention_weights, -1)

        num_points_scale = self.num_points_scale.to(dtype=query.dtype)

        vector = reference_points[:, :, None, :, :2] - reference_points[:, :, None, :, 2:]
        center = 0.5 * (reference_points[:, :, None, :, :2] + reference_points[:, :, None, :, 2:])

        sampling_locations = center + sampling_ratios * num_points_scale * vector * 0.5

        output = ms_deform_attn_core_pytorchv2(
            value,
            value_spatial_shapes,
            sampling_locations,
            attention_weights,
            self.num_points_list
        )
        return output
