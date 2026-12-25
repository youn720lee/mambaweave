"""LINEA-M dimensions and learning rate schedule."""
_base_ = "base.py"
output_dir = "output/linea_m"

backbone = "HGNetv2_B2"
use_lab = True
freeze_norm = False
in_channels_encoder = [384, 768, 1536]
hidden_dim = 256
dim_feedforward = 512
expansion = 0.34
depth_mult = 1.0
feat_channels_decoder = [hidden_dim] * 3
dec_layers = 4
eval_idx = dec_layers - 1

epochs = 24
lr_drop_list = [20]
lr = 0.0002
weight_decay = 0.0001
model_parameters = [
    {"params": "^(?=.*backbone)(?!.*norm|bn).*$", "lr": 0.00002},
    {"params": "^(?=.*backbone)(?=.*norm|bn).*$", "lr": 0.00002, "weight_decay": 0.0},
    {"params": "^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn|bias)).*$", "weight_decay": 0.0},
]
