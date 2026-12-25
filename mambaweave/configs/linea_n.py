"""LINEA-N dimensions and learning rate schedule."""
_base_ = "base.py"
output_dir = "output/linea_n"

backbone = "HGNetv2_B0"
use_lab = True
freeze_norm = False
in_channels_encoder = [256, 512, 1024]
hidden_dim = 128
dim_feedforward = 512
expansion = 0.34
depth_mult = 0.5
feat_channels_decoder = [hidden_dim] * 3
dec_layers = 3
eval_idx = dec_layers - 1

epochs = 72
lr_drop_list = [60]
lr = 0.0008
weight_decay = 0.0001
model_parameters = [
    {"params": "^(?=.*backbone)(?!.*norm|bn).*$", "lr": 0.0004},
    {"params": "^(?=.*backbone)(?=.*norm|bn).*$", "lr": 0.0004, "weight_decay": 0.0},
    {"params": "^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn|bias)).*$", "weight_decay": 0.0},
]
