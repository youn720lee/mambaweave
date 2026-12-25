"""LINEA-L dimensions and learning rate schedule."""
_base_ = "base.py"
output_dir = "output/linea_l"

backbone = "HGNetv2_B4"
use_lab = False
freeze_norm = True
in_channels_encoder = [512, 1024, 2048]
hidden_dim = 256
dim_feedforward = 1024
expansion = 0.5
depth_mult = 1.0
feat_channels_decoder = [hidden_dim] * 3
dec_layers = 6
eval_idx = dec_layers - 1
weight_dict = dict(loss_logits=4.0, loss_line=5.0)

epochs = 12
lr_drop_list = [11]
lr = 0.00025
weight_decay = 0.000125
model_parameters = [
    {"params": "^(?=.*backbone)(?!.*norm|bn).*$", "lr": 0.0000125},
    {"params": "^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn)).*$", "weight_decay": 0.0},
]
